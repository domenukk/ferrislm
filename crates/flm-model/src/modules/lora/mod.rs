//! Low-Rank Adaptation (`LoRA`) delta module: $y \mathrel{+}= 2.0 \cdot B(A(x))$.

use flm_common::{Error, Result};
use flm_safetensors::SafeTensors;

use crate::{
    constants::LORA_SCALE,
    loader::constants::{
        PREFIX_ATTN, PREFIX_LAYERS, PREFIX_MLP, PREFIX_QWEN_LINEAR_ATTN, PREFIX_SELF_ATTN, PROJ_B,
        PROJ_DENSE, PROJ_DOWN, PROJ_F, PROJ_G, PROJ_GATE, PROJ_IN_A, PROJ_IN_B, PROJ_IN_QKV,
        PROJ_IN_Z, PROJ_K, PROJ_KV_B, PROJ_O, PROJ_OUT, PROJ_Q, PROJ_Q_B, PROJ_UP, PROJ_V,
    },
    model::{AttentionModule, MlpModule, Model},
    modules::{dense_mlp::DenseMlp, gqa::GqaAttention, kda::KdaAttention, mla::MlaAttention},
};

const MAX_STACK_LORA_RANK: usize = 128;
const FORBIDDEN_TARGET_SUBSTR: &str = FORBIDDEN_EXPERTS_SUBSTR;
const PREFIX_PEFT_BASE_MODEL: &str = PEFT_BASE_MODEL_PREFIX;

/// Low-rank adaptation delta adapter.
///
/// Formula: $y \mathrel{+}= \text{scale} \cdot (B @ (A @ x))$.
///
/// Targets attention projections and dense MLP only; NEVER routed experts.
#[derive(Debug, Clone)]
pub struct LoraDelta {
    /// Adapter target identifier (e.g. `model.layers.0.attention.q_proj`).
    pub target: String,
    /// Input dimension.
    pub in_features: usize,
    /// Output dimension.
    pub out_features: usize,
    /// `LoRA` bottleneck rank ($r$).
    pub rank: usize,
    /// `LoRA` scaling factor ($\text{scale} = 2.0$).
    pub scale: f32,
    /// Down-projection matrix $A$ in row-major order ($r \times in\_features$).
    pub lora_a: Vec<f32>,
    /// Up-projection matrix $B$ in row-major order ($out\_features \times r$).
    pub lora_b: Vec<f32>,
}

/// Classification of a `LoRA` target tensor (`docs/design/training_and_quant.md` §9.1).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LoraTargetKind {
    /// Resident attention (`q_proj`, `k_proj`, `v_proj`, `o_proj`, etc.) or dense MLP projection.
    AttentionOrDense,
    /// Shared expert projection (`shared_experts` / `shared_expert`).
    SharedExpert,
    /// MoE router gate weight (`gate.weight` / `mlp.gate`).
    RouterGate,
    /// Paged per-expert projection (`experts.<expert_id>.<proj_name>`).
    RoutedExpert {
        /// Routed expert index ($e \in [0, E)$).
        expert_id: usize,
        /// Projection identifier (`up_proj`, `gate_proj`, `down_proj`, or `proj`).
        proj_name: String,
    },
}

const ROUTER_GATE_PATTERNS: [&str; 4] = [
    ".mlp.gate",
    ".router.gate",
    ".block_sparse_moe.gate",
    "gate.weight",
];
const EXPERTS_SEGMENT: &str = ".experts.";
const SHARED_EXPERTS_SEGMENT: &str = "shared_expert";

impl LoraDelta {
    /// Create and validate a new `LoRA` delta module, deriving `rank` from `lora_a.len / in_features`.
    ///
    /// # Errors
    /// Returns `Error::Tensor` if the target points to an expert projection (violating streaming
    /// immutability) or if matrix dimensions are mismatched.
    pub fn new(
        target: impl Into<String>,
        in_features: usize,
        out_features: usize,
        lora_a: Vec<f32>,
        lora_b: Vec<f32>,
    ) -> Result<Self> {
        Self::new_with_scale(
            target,
            in_features,
            out_features,
            LORA_SCALE,
            lora_a,
            lora_b,
        )
    }

    /// Create and validate a new `LoRA` delta module with an explicit scaling factor `alpha / r` (`L74.D.3`).
    ///
    /// # Errors
    /// Returns `Error::Tensor` if the target points to an expert projection or dimensions mismatch.
    pub fn new_with_scale(
        target: impl Into<String>,
        in_features: usize,
        out_features: usize,
        scale: f32,
        lora_a: Vec<f32>,
        lora_b: Vec<f32>,
    ) -> Result<Self> {
        let target_str = target.into();
        Self::validate_target(&target_str)?;
        Self::from_validated_parts(target_str, in_features, out_features, scale, lora_a, lora_b)
    }

    /// Create and validate a `LoRA` delta module targeting an MoE router gate (`gate.weight`, `[num_experts, hidden_size]`) (`L119.B.1`).
    ///
    /// # Errors
    /// Returns `Error::Tensor` if `target` is not a router gate target or matrix dimensions mismatch.
    pub fn new_router_gate(
        target: impl Into<String>,
        hidden_size: usize,
        num_experts: usize,
        scale: f32,
        lora_a: Vec<f32>,
        lora_b: Vec<f32>,
    ) -> Result<Self> {
        let target_str = target.into();
        if !Self::is_router_gate_target(&target_str) {
            return Err(Error::Tensor(format!(
                "Invalid MoE router gate LoRA target '{target_str}': expected router gate.weight"
            )));
        }
        Self::from_validated_parts(target_str, hidden_size, num_experts, scale, lora_a, lora_b)
    }

    /// Create and validate a paged per-expert `LoRA` delta `(A_e, B_e)` (`ParamFilterMode::SparseActiveExpertLora`, `L119.B.1`).
    ///
    /// # Errors
    /// Returns `Error::Tensor` if `target` does not identify routed expert `expert_id` or dimensions mismatch.
    pub fn new_paged_expert(
        target: impl Into<String>,
        expert_id: usize,
        in_features: usize,
        out_features: usize,
        scale: f32,
        lora_a: Vec<f32>,
        lora_b: Vec<f32>,
    ) -> Result<Self> {
        let target_str = target.into();
        match Self::parse_expert_target(&target_str) {
            Some((parsed_id, _)) if parsed_id == expert_id => {}
            Some((parsed_id, _)) => {
                return Err(Error::Tensor(format!(
                    "Paged expert LoRA target '{target_str}' parsed expert_id={parsed_id}, expected {expert_id}"
                )));
            }
            None => {
                return Err(Error::Tensor(format!(
                    "Paged expert LoRA target '{target_str}' must contain '.experts.{expert_id}.'"
                )));
            }
        }
        Self::from_validated_parts(target_str, in_features, out_features, scale, lora_a, lora_b)
    }

    fn from_validated_parts(
        target_str: String,
        in_features: usize,
        out_features: usize,
        scale: f32,
        lora_a: Vec<f32>,
        lora_b: Vec<f32>,
    ) -> Result<Self> {
        if in_features == 0 {
            return Err(Error::Tensor(format!(
                "LoRA target '{target_str}' has zero in_features"
            )));
        }

        let rank = lora_a.len().div_euclid(in_features);

        if rank == 0 || lora_a.len() != rank * in_features {
            return Err(Error::Tensor(format!(
                "LoRA A tensor length {} is not a positive multiple of in_features {}",
                lora_a.len(),
                in_features
            )));
        }
        if lora_b.len() != out_features * rank {
            return Err(Error::Tensor(format!(
                "LoRA B tensor length {} does not match expected out_features * rank ({}) for '{target_str}'",
                lora_b.len(),
                out_features * rank
            )));
        }

        Ok(Self {
            target: target_str,
            in_features,
            out_features,
            rank,
            scale,
            lora_a,
            lora_b,
        })
    }

    /// Classify a `LoRA` target tensor path (`AttentionOrDense`, `SharedExpert`, `RouterGate`, or `RoutedExpert`).
    #[must_use]
    pub fn classify_target(target: &str) -> LoraTargetKind {
        if let Some((expert_id, proj_name)) = Self::parse_expert_target(target) {
            return LoraTargetKind::RoutedExpert {
                expert_id,
                proj_name: proj_name.to_owned(),
            };
        }
        if target.contains(SHARED_EXPERTS_SEGMENT) {
            return LoraTargetKind::SharedExpert;
        }
        if Self::is_router_gate_target(target) {
            return LoraTargetKind::RouterGate;
        }
        LoraTargetKind::AttentionOrDense
    }

    /// Returns `true` if `target` refers to an MoE router gate (`mlp.gate`, `router.gate`, `gate.weight`) and not an expert projection (`L119.B.1`).
    #[must_use]
    pub fn is_router_gate_target(target: &str) -> bool {
        if target.contains(FORBIDDEN_TARGET_SUBSTR) || target.contains(SHARED_EXPERTS_SEGMENT) {
            return false;
        }
        if target.contains("gate_proj") {
            return false;
        }
        ROUTER_GATE_PATTERNS.iter().any(|pat| target.contains(pat))
    }

    /// Parse a routed expert target path such as `model.layers.0.mlp.experts.3.up_proj` into `(expert_id, proj_name)`.
    #[must_use]
    pub fn parse_expert_target(target: &str) -> Option<(usize, &str)> {
        let idx = target.find(EXPERTS_SEGMENT)?;
        let after = &target[idx + EXPERTS_SEGMENT.len()..];
        let (id_str, rest) = after.split_once('.')?;
        let expert_id = match id_str.parse::<usize>() {
            Ok(v) => v,
            Err(err) => {
                tracing::trace!(segment = %id_str, error = %err, "Failed to parse expert index in LoRA target");
                return None;
            }
        };
        let proj_name = rest
            .strip_suffix(SUFFIX_LORA_A_WEIGHT)
            .or_else(|| rest.strip_suffix(SUFFIX_LORA_B_WEIGHT))
            .or_else(|| rest.strip_suffix(SUFFIX_LORA_A_UPPER))
            .or_else(|| rest.strip_suffix(SUFFIX_LORA_B_UPPER))
            .or_else(|| rest.strip_suffix(SUFFIX_LORA_A_LOWER))
            .or_else(|| rest.strip_suffix(SUFFIX_LORA_B_LOWER))
            .unwrap_or(rest);
        if proj_name.is_empty() {
            return None;
        }
        Some((expert_id, proj_name))
    }

    /// Validates that a resident inference `LoRA` target never targets an expert projection.
    ///
    /// # Errors
    /// Returns `Error::Tensor` if the target touches routed or shared expert weights.
    pub fn validate_target(target: &str) -> Result<()> {
        if target.contains(FORBIDDEN_TARGET_SUBSTR) || target.contains(SHARED_EXPERTS_SEGMENT) {
            return Err(Error::Tensor(format!(
                "Forbidden LoRA target '{target}': LoRA must never target routed or shared experts"
            )));
        }
        Ok(())
    }

    /// Apply the low-rank delta in-place: $y \mathrel{+}= \text{scale} \cdot (B @ (A @ x))$.
    ///
    /// # Panics
    /// Panics if `x.len != self.in_features` or `y.len != self.out_features`.
    pub fn apply(&self, x: &[f32], y: &mut [f32]) {
        assert_eq!(x.len(), self.in_features, "LoRA input feature mismatch");
        assert_eq!(y.len(), self.out_features, "LoRA output feature mismatch");

        if self.rank <= MAX_STACK_LORA_RANK {
            let mut stack_h = [0.0f32; MAX_STACK_LORA_RANK];
            let h = stack_h.get_mut(..self.rank).unwrap_or(&mut []);
            for (h_val, a_row) in h.iter_mut().zip(self.lora_a.chunks_exact(self.in_features)) {
                *h_val = a_row.iter().zip(x).map(|(&a, &xi)| a * xi).sum();
            }
            for (y_val, b_row) in y.iter_mut().zip(self.lora_b.chunks_exact(self.rank)) {
                let acc: f32 = b_row.iter().zip(&*h).map(|(&b, &hi)| b * hi).sum();
                *y_val += self.scale * acc;
            }
        } else {
            let mut h = vec![0.0f32; self.rank];
            for (h_val, a_row) in h.iter_mut().zip(self.lora_a.chunks_exact(self.in_features)) {
                *h_val = a_row.iter().zip(x).map(|(&a, &xi)| a * xi).sum();
            }
            for (y_val, b_row) in y.iter_mut().zip(self.lora_b.chunks_exact(self.rank)) {
                let acc: f32 = b_row.iter().zip(&h).map(|(&b, &hi)| b * hi).sum();
                *y_val += self.scale * acc;
            }
        }
    }

    /// Accumulate analytical gradients `(d_lora_a, d_lora_b)` and input gradient `dx` for $y \mathrel{+}= \text{scale} \cdot B(A(x))$.
    ///
    /// # Panics
    /// Panics if slice lengths do not match `(in_features, out_features, rank * in_features, out_features * rank)`.
    pub fn backward_accumulate(
        &self,
        x: &[f32],
        dy: &[f32],
        d_lora_a: &mut [f32],
        d_lora_b: &mut [f32],
        dx: &mut [f32],
    ) {
        assert_eq!(x.len(), self.in_features, "LoRA backward x mismatch");
        assert_eq!(dy.len(), self.out_features, "LoRA backward dy mismatch");
        assert_eq!(
            d_lora_a.len(),
            self.lora_a.len(),
            "LoRA backward dA mismatch"
        );
        assert_eq!(
            d_lora_b.len(),
            self.lora_b.len(),
            "LoRA backward dB mismatch"
        );
        assert_eq!(dx.len(), self.in_features, "LoRA backward dx mismatch");

        let mut u = vec![0.0_f32; self.rank];
        for (u_r, a_row) in u.iter_mut().zip(self.lora_a.chunks_exact(self.in_features)) {
            *u_r = a_row.iter().zip(x).map(|(&a, &xi)| a * xi).sum();
        }

        let mut du = vec![0.0_f32; self.rank];
        for ((&dy_o, b_row), db_row) in dy
            .iter()
            .zip(self.lora_b.chunks_exact(self.rank))
            .zip(d_lora_b.chunks_exact_mut(self.rank))
        {
            if dy_o == 0.0 {
                continue;
            }
            let scaled_dy = self.scale * dy_o;
            for ((db_val, &u_r), (du_r, &b_val)) in db_row
                .iter_mut()
                .zip(u.iter())
                .zip(du.iter_mut().zip(b_row.iter()))
            {
                *db_val += scaled_dy * u_r;
                *du_r += scaled_dy * b_val;
            }
        }

        for ((&du_r, a_row), da_row) in du
            .iter()
            .zip(self.lora_a.chunks_exact(self.in_features))
            .zip(d_lora_a.chunks_exact_mut(self.in_features))
        {
            if du_r == 0.0 {
                continue;
            }
            for ((da_val, &x_i), (dx_i, &a_val)) in da_row
                .iter_mut()
                .zip(x.iter())
                .zip(dx.iter_mut().zip(a_row.iter()))
            {
                *da_val += du_r * x_i;
                *dx_i += du_r * a_val;
            }
        }
    }
}

/// Paged per-expert `LoRA` bank and router gate `LoRA` for a streamed MoE layer (`L119.B.1`, `docs/design/training_and_quant.md` §9.1).
#[derive(Debug, Clone)]
pub struct PagedExpertLoraBank {
    /// Layer index (`0..num_layers`).
    pub layer_idx: usize,
    /// Hidden state dimension ($D$).
    pub hidden_size: usize,
    /// Total number of routed experts ($E$).
    pub num_experts: usize,
    /// Number of routed active experts per token ($k \le E$).
    pub top_k: usize,
    /// Trainable `LoRA` adapter for the MoE router gate (`gate.weight`, `[num_experts, hidden_size]`).
    pub router_gate_lora: LoraDelta,
    /// Paged table of per-expert `LoRA` adapters `(A_e, B_e)` (`[hidden_size, hidden_size]` effective delta per expert).
    pub expert_adapters: Vec<LoraDelta>,
}

impl PagedExpertLoraBank {
    /// Construct a deterministic seeded [`PagedExpertLoraBank`] for layer `layer_idx`.
    ///
    /// # Errors
    /// Returns `Error::Tensor` if dimensions are zero or `top_k > num_experts`.
    pub fn new_seeded(
        layer_idx: usize,
        hidden_size: usize,
        num_experts: usize,
        top_k: usize,
        rank: usize,
        scale: f32,
        seed: u64,
    ) -> Result<Self> {
        if hidden_size == 0 || num_experts == 0 || top_k == 0 || top_k > num_experts || rank == 0 {
            return Err(Error::Tensor(format!(
                "Invalid PagedExpertLoraBank dims: hidden={hidden_size}, experts={num_experts}, top_k={top_k}, rank={rank}"
            )));
        }
        let mut state =
            seed.wrapping_add((layer_idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)) | 1;
        let mut next_small_f32 = || -> f32 {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let unit = f32::from((state & 0xFFFF) as u16) / 32768.0 - 1.0;
            unit * 0.05
        };

        let router_a: Vec<f32> = (0..rank * hidden_size)
            .map(|_idx| next_small_f32())
            .collect();
        let router_b: Vec<f32> = (0..num_experts * rank)
            .map(|_idx| next_small_f32())
            .collect();
        let router_gate_lora = LoraDelta::new_router_gate(
            format!("model.layers.{layer_idx}.mlp.gate.weight"),
            hidden_size,
            num_experts,
            scale,
            router_a,
            router_b,
        )?;

        let mut expert_adapters = Vec::with_capacity(num_experts);
        for e in 0..num_experts {
            let exp_a: Vec<f32> = (0..rank * hidden_size)
                .map(|_idx| next_small_f32())
                .collect();
            let exp_b: Vec<f32> = (0..hidden_size * rank)
                .map(|_idx| next_small_f32())
                .collect();
            let adapter = LoraDelta::new_paged_expert(
                format!("model.layers.{layer_idx}.mlp.experts.{e}.down_proj"),
                e,
                hidden_size,
                hidden_size,
                scale,
                exp_a,
                exp_b,
            )?;
            expert_adapters.push(adapter);
        }

        Ok(Self {
            layer_idx,
            hidden_size,
            num_experts,
            top_k,
            router_gate_lora,
            expert_adapters,
        })
    }

    /// Compute router logits $z = W_{\text{gate}} x + \Delta_{\text{gate}}(x)$, select exact `top_k` expert IDs, and return `(top_k_indices, top_k_probs, full_logits)`.
    #[must_use]
    pub fn route_top_k(
        &self,
        base_gate_weight: &[f32],
        x: &[f32],
        include_router_lora: bool,
    ) -> (Vec<usize>, Vec<f32>, Vec<f32>) {
        let mut logits = vec![0.0_f32; self.num_experts];
        for (logit, row) in logits
            .iter_mut()
            .zip(base_gate_weight.chunks_exact(self.hidden_size))
        {
            *logit = row.iter().zip(x).map(|(&w, &xi)| w * xi).sum();
        }
        if include_router_lora {
            self.router_gate_lora.apply(x, &mut logits);
        }

        let mut indexed: Vec<(usize, f32)> = logits.iter().copied().enumerate().collect();
        indexed.sort_by(|a, b| {
            b.1.partial_cmp(&a.1)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.0.cmp(&b.0))
        });
        indexed.truncate(self.top_k);

        let max_logit = indexed
            .iter()
            .map(|&(_, v)| v)
            .fold(f32::NEG_INFINITY, f32::max);
        let mut exp_vals: Vec<f32> = indexed
            .iter()
            .map(|&(_, v)| (v - max_logit).exp())
            .collect();
        let sum_exp: f32 = exp_vals.iter().sum::<f32>().max(1e-12);
        for p in &mut exp_vals {
            *p /= sum_exp;
        }
        let indices: Vec<usize> = indexed.into_iter().map(|(idx, _)| idx).collect();
        (indices, exp_vals, logits)
    }

    /// Execute a single-token MoE forward pass strictly evaluating the routed `top_k` active experts (`L119.B.1`).
    #[must_use]
    pub fn forward_moe_token(
        &self,
        base_gate_weight: &[f32],
        base_expert_weights: &[Vec<f32>],
        x: &[f32],
        include_router_lora: bool,
        include_expert_lora: bool,
    ) -> (Vec<f32>, Vec<usize>, Vec<f32>) {
        let (top_k_indices, top_k_probs, _logits) =
            self.route_top_k(base_gate_weight, x, include_router_lora);
        let mut out = x.to_vec();
        for (&expert_id, &prob) in top_k_indices.iter().zip(top_k_probs.iter()) {
            let mut expert_out = vec![0.0_f32; self.hidden_size];
            if let Some(exp_w) = base_expert_weights.get(expert_id) {
                for (y_val, row) in expert_out
                    .iter_mut()
                    .zip(exp_w.chunks_exact(self.hidden_size))
                {
                    *y_val = row.iter().zip(x).map(|(&w, &xi)| w * xi).sum();
                }
            }
            if include_expert_lora && let Some(adapter) = self.expert_adapters.get(expert_id) {
                adapter.apply(x, &mut expert_out);
            }
            for (o_val, &e_val) in out.iter_mut().zip(expert_out.iter()) {
                *o_val += prob * e_val;
            }
        }
        (out, top_k_indices, top_k_probs)
    }

    /// Accumulate analytical MoE gradients strictly for the routed `top_k` active experts and router gate (`L119.B.1`).
    pub fn backward_moe_token(
        &self,
        base_gate_weight: &[f32],
        base_expert_weights: &[Vec<f32>],
        x: &[f32],
        dy: &[f32],
        (include_router_lora, include_expert_lora): (bool, bool),
        grads: &mut SparseMoeLoraGrads,
    ) -> (Vec<f32>, Vec<usize>) {
        let (top_k_indices, top_k_probs, _logits) =
            self.route_top_k(base_gate_weight, x, include_router_lora);
        let mut dx = dy.to_vec();
        let mut alphas = vec![0.0_f32; top_k_indices.len()];

        for ((slot_idx, &expert_id), &prob) in
            top_k_indices.iter().enumerate().zip(top_k_probs.iter())
        {
            let mut expert_out = vec![0.0_f32; self.hidden_size];
            if let Some(exp_w) = base_expert_weights.get(expert_id) {
                for (y_val, row) in expert_out
                    .iter_mut()
                    .zip(exp_w.chunks_exact(self.hidden_size))
                {
                    *y_val = row.iter().zip(x).map(|(&w, &xi)| w * xi).sum();
                }
            }
            if include_expert_lora && let Some(adapter) = self.expert_adapters.get(expert_id) {
                adapter.apply(x, &mut expert_out);
            }
            if let Some(alpha_slot) = alphas.get_mut(slot_idx) {
                *alpha_slot = dy
                    .iter()
                    .zip(expert_out.iter())
                    .map(|(&g, &f)| g * f)
                    .sum::<f32>();
            }
            let df_e: Vec<f32> = dy.iter().map(|&g| prob * g).collect();
            if let Some(exp_w) = base_expert_weights.get(expert_id) {
                for (&df_val, row) in df_e.iter().zip(exp_w.chunks_exact(self.hidden_size)) {
                    for (dx_i, &w_oi) in dx.iter_mut().zip(row.iter()) {
                        *dx_i += df_val * w_oi;
                    }
                }
            }
            if include_expert_lora
                && let (Some(adapter), Some(da), Some(db)) = (
                    self.expert_adapters.get(expert_id),
                    grads.d_expert_lora_a.get_mut(expert_id),
                    grads.d_expert_lora_b.get_mut(expert_id),
                )
            {
                adapter.backward_accumulate(x, &df_e, da, db, &mut dx);
            }
        }

        let mean_alpha: f32 = top_k_probs
            .iter()
            .zip(alphas.iter())
            .map(|(&p, &a)| p * a)
            .sum();
        let mut dz_full = vec![0.0_f32; self.num_experts];
        for ((&expert_id, &prob), &alpha) in top_k_indices
            .iter()
            .zip(top_k_probs.iter())
            .zip(alphas.iter())
        {
            if let Some(dz_slot) = dz_full.get_mut(expert_id) {
                *dz_slot = prob * (alpha - mean_alpha);
            }
        }

        for (&dz_e, row) in dz_full
            .iter()
            .zip(base_gate_weight.chunks_exact(self.hidden_size))
        {
            if dz_e != 0.0 {
                for (dx_i, &w_i) in dx.iter_mut().zip(row.iter()) {
                    *dx_i += dz_e * w_i;
                }
            }
        }
        if include_router_lora {
            self.router_gate_lora.backward_accumulate(
                x,
                &dz_full,
                &mut grads.d_router_lora_a,
                &mut grads.d_router_lora_b,
                &mut dx,
            );
        }
        (dx, top_k_indices)
    }
}

/// Gradient accumulator buffers for [`PagedExpertLoraBank`] (`L119.B.1`).
#[derive(Debug, Clone)]
pub struct SparseMoeLoraGrads {
    /// Gradient for `router_gate_lora.lora_a` (`[rank, hidden_size]`).
    pub d_router_lora_a: Vec<f32>,
    /// Gradient for `router_gate_lora.lora_b` (`[num_experts, rank]`).
    pub d_router_lora_b: Vec<f32>,
    /// Per-expert gradients for `expert_adapters[e].lora_a` (`[rank, hidden_size]`).
    pub d_expert_lora_a: Vec<Vec<f32>>,
    /// Per-expert gradients for `expert_adapters[e].lora_b` (`[hidden_size, rank]`).
    pub d_expert_lora_b: Vec<Vec<f32>>,
}

impl SparseMoeLoraGrads {
    /// Allocate zeroed gradient buffers matching `bank`.
    #[must_use]
    pub fn zeros_for_bank(bank: &PagedExpertLoraBank) -> Self {
        Self {
            d_router_lora_a: vec![0.0_f32; bank.router_gate_lora.lora_a.len()],
            d_router_lora_b: vec![0.0_f32; bank.router_gate_lora.lora_b.len()],
            d_expert_lora_a: bank
                .expert_adapters
                .iter()
                .map(|a| vec![0.0_f32; a.lora_a.len()])
                .collect(),
            d_expert_lora_b: bank
                .expert_adapters
                .iter()
                .map(|a| vec![0.0_f32; a.lora_b.len()])
                .collect(),
        }
    }
}

fn load_tensor_f32(st: &SafeTensors, name: &str) -> Result<Vec<f32>> {
    let desc = st
        .desc(name)
        .ok_or_else(|| Error::Tensor(format!("Tensor '{name}' not found in safetensors")))?;
    let bytes = st.tensor_bytes(name)?;
    decode_lora_float_bytes(name, desc.dtype, bytes.as_ref())
        .map_err(|err| Error::Tensor(format!("{err}")))
}

fn resolve_scale_from_safetensors_meta(st: &SafeTensors) -> f32 {
    let meta = st.metadata();
    let alpha_opt = meta
        .get(META_KEY_LORA_ALPHA)
        .or_else(|| meta.get(META_KEY_ALPHA))
        .and_then(|s| match s.parse::<f32>() {
            Ok(v) => Some(v),
            Err(err) => {
                tracing::debug!(value = %s, error = %err, "Failed to parse LoRA alpha metadata");
                None
            }
        });
    let rank_opt = meta
        .get(META_KEY_R)
        .or_else(|| meta.get(META_KEY_RANK))
        .and_then(|s| match s.parse::<f32>() {
            Ok(v) => Some(v),
            Err(err) => {
                tracing::debug!(value = %s, error = %err, "Failed to parse LoRA rank metadata");
                None
            }
        });
    if let (Some(alpha), Some(r)) = (alpha_opt, rank_opt)
        && r > 0.0
    {
        alpha / r
    } else {
        LORA_SCALE
    }
}

fn load_lora_raw_pair(
    st: &SafeTensors,
    target_prefix: &str,
) -> Result<Option<(Vec<f32>, Vec<f32>)>> {
    let candidates = [
        (
            format!("{target_prefix}{SUFFIX_LORA_A_UPPER}"),
            format!("{target_prefix}{SUFFIX_LORA_B_UPPER}"),
        ),
        (
            format!("{target_prefix}{SUFFIX_LORA_A_LOWER}"),
            format!("{target_prefix}{SUFFIX_LORA_B_LOWER}"),
        ),
        (
            format!("{target_prefix}{SUFFIX_LORA_A_WEIGHT}"),
            format!("{target_prefix}{SUFFIX_LORA_B_WEIGHT}"),
        ),
        (
            format!("{PREFIX_PEFT_BASE_MODEL}{target_prefix}{SUFFIX_LORA_A_WEIGHT}"),
            format!("{PREFIX_PEFT_BASE_MODEL}{target_prefix}{SUFFIX_LORA_B_WEIGHT}"),
        ),
    ];
    for (a_name, b_name) in &candidates {
        if st.desc(a_name).is_some() && st.desc(b_name).is_some() {
            let lora_a = load_tensor_f32(st, a_name)?;
            let lora_b = load_tensor_f32(st, b_name)?;
            return Ok(Some((lora_a, lora_b)));
        }
    }
    Ok(None)
}

fn load_lora_delta(
    st: &SafeTensors,
    target_prefix: &str,
    in_features: usize,
    out_features: usize,
) -> Result<Option<LoraDelta>> {
    let Some((lora_a, lora_b)) = load_lora_raw_pair(st, target_prefix)? else {
        return Ok(None);
    };
    let scale = resolve_scale_from_safetensors_meta(st);
    let delta = LoraDelta::new_with_scale(
        target_prefix,
        in_features,
        out_features,
        scale,
        lora_a,
        lora_b,
    )?;
    Ok(Some(delta))
}

fn attach_lora_to_kda_qwen(kda: &mut KdaAttention, st: &SafeTensors, l: usize) -> Result<usize> {
    let mut count = 0;
    let p = format!("{PREFIX_LAYERS}{l}{PREFIX_QWEN_LINEAR_ATTN}");
    let scale = resolve_scale_from_safetensors_meta(st);
    let in_feat = kda.q_proj.in_features;

    let qkv_prefix = format!("{p}{PROJ_IN_QKV}");
    if let Some((lora_a, lora_b)) = load_lora_raw_pair(st, &qkv_prefix)? {
        let rank = lora_a.len().div_euclid(in_feat.max(1));
        if rank > 0 {
            let expanded = expand_kda_in_proj_qkv_lora_b(kda, &qkv_prefix, in_feat, rank, &lora_b)?;
            kda.q_lora = Some(LoraDelta::new_with_scale(
                format!("{p}{PROJ_Q}"),
                in_feat,
                expanded.expanded_rows,
                scale,
                lora_a.clone(),
                expanded.q_b,
            )?);
            kda.k_lora = Some(LoraDelta::new_with_scale(
                format!("{p}{PROJ_K}"),
                in_feat,
                expanded.expanded_rows,
                scale,
                lora_a.clone(),
                expanded.k_b,
            )?);
            kda.v_lora = Some(LoraDelta::new_with_scale(
                format!("{p}{PROJ_V}"),
                in_feat,
                expanded.expanded_rows,
                scale,
                lora_a,
                expanded.v_b,
            )?);
            count += 3;
        }
    }

    let proj_a_prefix = format!("{p}{PROJ_IN_A}");
    if let Some((lora_a, lora_b)) = load_lora_raw_pair(st, &proj_a_prefix)? {
        let rank = lora_a.len().div_euclid(in_feat.max(1));
        if rank > 0 {
            let f_b = expand_kda_in_proj_a_lora_b(kda, &proj_a_prefix, in_feat, rank, &lora_b)?;
            kda.f_lora = Some(LoraDelta::new_with_scale(
                proj_a_prefix,
                in_feat,
                kda.f_proj.out_features,
                scale,
                lora_a,
                f_b,
            )?);
            count += 1;
        }
    }

    try_attach_proj(
        &mut kda.b_lora,
        st,
        &p,
        PROJ_IN_B,
        kda.b_proj.in_features,
        kda.b_proj.out_features,
        &mut count,
    )?;
    try_attach_proj(
        &mut kda.g_lora,
        st,
        &p,
        PROJ_IN_Z,
        kda.g_proj.in_features,
        kda.g_proj.out_features,
        &mut count,
    )?;
    try_attach_proj(
        &mut kda.o_lora,
        st,
        &p,
        PROJ_OUT,
        kda.o_proj.in_features,
        kda.o_proj.out_features,
        &mut count,
    )?;
    Ok(count)
}

fn try_attach_proj(
    slot: &mut Option<LoraDelta>,
    st: &SafeTensors,
    prefix: &str,
    proj: &str,
    in_features: usize,
    out_features: usize,
    count: &mut usize,
) -> Result<()> {
    if let Some(d) = load_lora_delta(st, &format!("{prefix}{proj}"), in_features, out_features)? {
        *slot = Some(d);
        *count += 1;
    }
    Ok(())
}

fn attach_lora_to_kda(kda: &mut KdaAttention, st: &SafeTensors, l: usize) -> Result<usize> {
    let qwen_loaded = attach_lora_to_kda_qwen(kda, st, l)?;
    if qwen_loaded > 0 {
        return Ok(qwen_loaded);
    }
    let mut count = 0;
    let p = format!("{PREFIX_LAYERS}{l}{PREFIX_ATTN}");
    try_attach_proj(
        &mut kda.q_lora,
        st,
        &p,
        PROJ_Q,
        kda.q_proj.in_features,
        kda.q_proj.out_features,
        &mut count,
    )?;
    try_attach_proj(
        &mut kda.k_lora,
        st,
        &p,
        PROJ_K,
        kda.k_proj.in_features,
        kda.k_proj.out_features,
        &mut count,
    )?;
    try_attach_proj(
        &mut kda.v_lora,
        st,
        &p,
        PROJ_V,
        kda.v_proj.in_features,
        kda.v_proj.out_features,
        &mut count,
    )?;
    try_attach_proj(
        &mut kda.f_lora,
        st,
        &p,
        PROJ_F,
        kda.f_proj.in_features,
        kda.f_proj.out_features,
        &mut count,
    )?;
    try_attach_proj(
        &mut kda.b_lora,
        st,
        &p,
        PROJ_B,
        kda.b_proj.in_features,
        kda.b_proj.out_features,
        &mut count,
    )?;
    try_attach_proj(
        &mut kda.g_lora,
        st,
        &p,
        PROJ_G,
        kda.g_proj.in_features,
        kda.g_proj.out_features,
        &mut count,
    )?;
    try_attach_proj(
        &mut kda.o_lora,
        st,
        &p,
        PROJ_O,
        kda.o_proj.in_features,
        kda.o_proj.out_features,
        &mut count,
    )?;
    Ok(count)
}

fn attach_lora_to_mla(mla: &mut MlaAttention, st: &SafeTensors, l: usize) -> Result<usize> {
    let mut count = 0;
    let p = format!("{PREFIX_LAYERS}{l}{PREFIX_ATTN}");
    try_attach_proj(
        &mut mla.q_b_lora,
        st,
        &p,
        PROJ_Q_B,
        mla.q_b_proj.in_features,
        mla.q_b_proj.out_features,
        &mut count,
    )?;
    try_attach_proj(
        &mut mla.kv_b_lora,
        st,
        &p,
        PROJ_KV_B,
        mla.kv_b_proj.in_features,
        mla.kv_b_proj.out_features,
        &mut count,
    )?;
    if let Some(g_proj) = &mla.g_proj {
        try_attach_proj(
            &mut mla.g_lora,
            st,
            &p,
            PROJ_G,
            g_proj.in_features,
            g_proj.out_features,
            &mut count,
        )?;
    }
    try_attach_proj(
        &mut mla.dense_lora,
        st,
        &p,
        PROJ_DENSE,
        mla.dense.in_features,
        mla.dense.out_features,
        &mut count,
    )?;
    Ok(count)
}

mod attach;
mod helpers;

pub use attach::{
    LoraActivation, attach_lora_adapters, find_lora_path, parse_invocation_tokens_str,
    parse_lora_activation_from_adapter_config_json, parse_lora_activation_from_gguf,
    parse_lora_activation_from_metadata, parse_lora_activation_from_safetensors,
    read_lora_activation_from_path,
};
pub use helpers::{
    BARE_LAYERS_PREFIX, BARE_LORA_A_KEYS, BARE_LORA_B_KEYS, CANONICAL_LM_HEAD_TARGET,
    ExpandedKdaQkvLoraB, FORBIDDEN_EXPERTS_SUBSTR, FUSED_QK_SPLITS, GATE_INTERLEAVE_FACTOR,
    KdaQkvLoraShape, LM_HEAD_TARGET_ALIASES, LoraMatrixRole, META_KEY_ALPHA, META_KEY_LORA_ALPHA,
    META_KEY_R, META_KEY_RANK, MODEL_LAYERS_PREFIX, PEFT_BASE_MODEL_PREFIX, SUFFIX_LORA_A_LOWER,
    SUFFIX_LORA_A_LOWER_WEIGHT, SUFFIX_LORA_A_UPPER, SUFFIX_LORA_A_WEIGHT, SUFFIX_LORA_B_LOWER,
    SUFFIX_LORA_B_LOWER_WEIGHT, SUFFIX_LORA_B_UPPER, SUFFIX_LORA_B_WEIGHT, ScaledLoraSlice,
    attach_scaled_lora_to_layer, decode_lora_float_bytes, deinterleave_gate_lora_b,
    expand_kda_in_proj_a_lora_b, expand_kda_in_proj_qkv_lora_b, fuse_or_set_lora_delta,
    lora_safetensors_dtype_bytes, parse_peft_lora_tensor_name, replicate_lora_b_blocks,
    validate_kda_in_proj_a_dims, validate_kda_in_proj_qkv_dims, validate_layer_lora_proj_dims,
};
