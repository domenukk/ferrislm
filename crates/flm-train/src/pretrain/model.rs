//! Trainable multi-layer dense and `MoE` parameter containers and `AdamW` step helpers for
//! causal from-scratch pretraining (`L119.B.4`, `L179.D`).

use crate::{
    distil::TrainableLinear,
    finetune::JobError,
    optim::{
        AdamWConfig, AdamWOptimizer, DEFAULT_MAX_GRAD_NORM, JobSeededRng,
        clip_gradients_by_global_norm,
    },
    pretrain::PretrainArchPreset,
    student::StudentInitScheme,
    trainer::usize_to_f32_bounded,
};

const MIN_HEAD_DIM: usize = 2;
const HEAD_COUNT_FOUR: usize = 4;
const HEAD_COUNT_TWO: usize = 2;
const HEAD_COUNT_ONE: usize = 1;
const MIN_FOUR_HEAD_HIDDEN: usize = 8;
const MIN_TWO_HEAD_HIDDEN: usize = 4;
const MUP_REFERENCE_HIDDEN_SIZE: f32 = 32.0;
const MUP_REFERENCE_LAYERS: f32 = 2.0;

#[must_use]
fn mup_scaled_learning_rate(learning_rate: f32, hidden_size: usize, num_layers: usize) -> f32 {
    let h_f32 = usize_to_f32_bounded(hidden_size.max(1));
    let l_f32 = usize_to_f32_bounded(num_layers.max(1));
    let width_scale = (MUP_REFERENCE_HIDDEN_SIZE / h_f32).min(1.0);
    let depth_scale = (MUP_REFERENCE_LAYERS / l_f32).sqrt().min(1.0);
    learning_rate * width_scale * depth_scale
}

/// Resolve a causal attention head count dividing `hidden_size` with an even `head_dim >= 2`.
pub(crate) fn resolve_pretrain_heads(hidden_size: usize) -> Result<usize, JobError> {
    if hidden_size < MIN_HEAD_DIM || !hidden_size.is_multiple_of(MIN_HEAD_DIM) {
        return Err(JobError::Checkpoint(format!(
            "pretrain hidden_size ({hidden_size}) must be even and >= {MIN_HEAD_DIM} for RoPE"
        )));
    }
    if hidden_size >= MIN_FOUR_HEAD_HIDDEN && hidden_size.is_multiple_of(MIN_FOUR_HEAD_HIDDEN) {
        Ok(HEAD_COUNT_FOUR)
    } else if hidden_size >= MIN_TWO_HEAD_HIDDEN && hidden_size.is_multiple_of(MIN_TWO_HEAD_HIDDEN)
    {
        Ok(HEAD_COUNT_TWO)
    } else {
        Ok(HEAD_COUNT_ONE)
    }
}

/// Trainable `SwiGLU` expert for a sparse `MoE` pretraining layer (`MicroMoe120m`).
#[derive(Debug, Clone)]
pub struct PretrainMoeExpert {
    /// Expert `gate_proj` (`[hidden_size, hidden_size]`).
    pub gate: TrainableLinear,
    /// Expert `up_proj` (`[hidden_size, hidden_size]`).
    pub up: TrainableLinear,
    /// Expert `down_proj` (`[hidden_size, hidden_size]`).
    pub down: TrainableLinear,
}

impl PretrainMoeExpert {
    /// Zero accumulated parameter gradients on this expert.
    pub fn zero_grad(&mut self) {
        self.gate.zero_grad();
        self.up.zero_grad();
        self.down.zero_grad();
    }
}

/// Trainable causal transformer layer (`RMSNorm` + `RoPE` + multi-head causal attention + `SwiGLU` / `MoE`).
#[derive(Debug, Clone)]
pub struct PretrainLayer {
    /// Pre-attention `RMSNorm` weight (`[hidden_size]`).
    pub input_layernorm: Vec<f32>,
    /// Gradient buffer for `input_layernorm` (`[hidden_size]`).
    pub grad_input_layernorm: Vec<f32>,
    /// Query projection (`[hidden_size, hidden_size]`).
    pub q_proj: TrainableLinear,
    /// Key projection (`[hidden_size, hidden_size]`).
    pub k_proj: TrainableLinear,
    /// Value projection (`[hidden_size, hidden_size]`).
    pub v_proj: TrainableLinear,
    /// Attention output projection (`[hidden_size, hidden_size]`).
    pub o_proj: TrainableLinear,
    /// Post-attention `RMSNorm` weight (`[hidden_size]`).
    pub post_attention_layernorm: Vec<f32>,
    /// Gradient buffer for `post_attention_layernorm` (`[hidden_size]`).
    pub grad_post_attention_layernorm: Vec<f32>,
    /// Shared/dense `SwiGLU` gate projection (`[hidden_size, hidden_size]`).
    pub gate_proj: TrainableLinear,
    /// Shared/dense `SwiGLU` up projection (`[hidden_size, hidden_size]`).
    pub up_proj: TrainableLinear,
    /// Shared/dense `SwiGLU` down projection (`[hidden_size, hidden_size]`).
    pub down_proj: TrainableLinear,
    /// Sparse `MoE` top-$k$ router gate (`[num_experts, hidden_size]` when `arch.is_moe()`).
    pub router_gate: TrainableLinear,
    /// Routed `SwiGLU` experts (`len == arch.num_experts()`).
    pub experts: Vec<PretrainMoeExpert>,
}

impl PretrainLayer {
    /// Zero all norm, attention, router, and expert gradients on this layer.
    pub fn zero_grad(&mut self) {
        self.grad_input_layernorm.fill(0.0);
        self.q_proj.zero_grad();
        self.k_proj.zero_grad();
        self.v_proj.zero_grad();
        self.o_proj.zero_grad();
        self.grad_post_attention_layernorm.fill(0.0);
        self.gate_proj.zero_grad();
        self.up_proj.zero_grad();
        self.down_proj.zero_grad();
        self.router_gate.zero_grad();
        for exp in &mut self.experts {
            exp.zero_grad();
        }
    }
}

/// Complete trainable state and `AdamW` optimizer for causal multi-token pretraining (`L179.D`).
#[derive(Debug, Clone)]
pub struct PretrainModelState {
    /// Architecture preset (`Nano15m`, `MicroMoe120m`, `Compact350m`).
    pub arch: PretrainArchPreset,
    /// Vocabulary size (`vocab_size`).
    pub vocab_size: usize,
    /// Hidden dimension (`hidden_size`).
    pub hidden_size: usize,
    /// Number of causal attention heads dividing `hidden_size`.
    pub num_heads: usize,
    /// Tied token embedding lookup table (`[vocab_size, hidden_size]`).
    pub embed_tokens: Vec<f32>,
    /// Accumulated embedding gradient buffer (`[vocab_size, hidden_size]`).
    pub grad_embed_tokens: Vec<f32>,
    /// Trainable causal transformer decoder layers (`len == num_layers`).
    pub layers: Vec<PretrainLayer>,
    /// Final `RMSNorm` scale weight (`[hidden_size]`).
    pub final_norm: Vec<f32>,
    /// Accumulated gradient buffer for `final_norm` (`[hidden_size]`).
    pub grad_final_norm: Vec<f32>,
    /// Output `lm_head` tied to `embed_tokens` (`[vocab_size, hidden_size]`).
    pub lm_head: TrainableLinear,
    /// Stateful `AdamW` optimizer over all trainable tensors.
    pub opt: AdamWOptimizer,
}

fn init_single_pretrain_layer(
    arch: PretrainArchPreset,
    h: usize,
    num_layers: usize,
    rng: &mut JobSeededRng,
    opt_sizes: &mut Vec<usize>,
) -> PretrainLayer {
    let num_experts = arch.num_experts();
    let sample_lin = |is_res: bool, r: &mut JobSeededRng| TrainableLinear {
        in_features: h,
        out_features: h,
        master_weights: StudentInitScheme::ScaledResidual
            .sample_matrix(h, h, num_layers, is_res, r),
        grad_weights: vec![0.0_f32; h * h],
    };
    let q_proj = sample_lin(false, rng);
    let k_proj = sample_lin(false, rng);
    let v_proj = sample_lin(false, rng);
    let o_proj = sample_lin(true, rng);
    let gate_proj = sample_lin(false, rng);
    let up_proj = sample_lin(false, rng);
    let down_proj = sample_lin(true, rng);
    let router_gate = if arch.is_moe() {
        TrainableLinear {
            in_features: h,
            out_features: num_experts,
            master_weights: StudentInitScheme::XavierNormal.sample_matrix(
                num_experts,
                h,
                num_layers,
                false,
                rng,
            ),
            grad_weights: vec![0.0_f32; num_experts * h],
        }
    } else {
        TrainableLinear {
            in_features: 1,
            out_features: 1,
            master_weights: vec![0.0_f32],
            grad_weights: vec![0.0_f32],
        }
    };
    let experts: Vec<PretrainMoeExpert> = (0..num_experts)
        .map(|_idx| PretrainMoeExpert {
            gate: sample_lin(false, rng),
            up: sample_lin(false, rng),
            down: sample_lin(true, rng),
        })
        .collect();

    opt_sizes.push(h);
    opt_sizes.extend([h * h; 4]);
    opt_sizes.push(h);
    opt_sizes.extend([h * h; 3]);
    opt_sizes.push(router_gate.master_weights.len());
    opt_sizes.extend(std::iter::repeat_n(h * h, num_experts * 3));

    PretrainLayer {
        input_layernorm: vec![1.0_f32; h],
        grad_input_layernorm: vec![0.0_f32; h],
        q_proj,
        k_proj,
        v_proj,
        o_proj,
        post_attention_layernorm: vec![1.0_f32; h],
        grad_post_attention_layernorm: vec![0.0_f32; h],
        gate_proj,
        up_proj,
        down_proj,
        router_gate,
        experts,
    }
}

impl PretrainModelState {
    /// Initialize a deterministic multi-layer causal [`PretrainModelState`].
    ///
    /// # Errors
    /// Returns [`JobError::Checkpoint`] if `vocab_size == 0`, `num_layers == 0`, or `hidden_size` is odd / `< 2`.
    pub fn init_seeded(
        arch: PretrainArchPreset,
        vocab_size: usize,
        hidden_size: usize,
        num_layers: usize,
        seed: u64,
    ) -> Result<Self, JobError> {
        if vocab_size == 0 || num_layers == 0 {
            return Err(JobError::Checkpoint(format!(
                "pretrain requires vocab_size > 0 and num_layers > 0 (got vocab_size={vocab_size}, num_layers={num_layers})"
            )));
        }
        let num_heads = resolve_pretrain_heads(hidden_size)?;
        let mut rng = JobSeededRng::new(seed);
        let embed_tokens = StudentInitScheme::ScaledResidual.sample_matrix(
            vocab_size,
            hidden_size,
            num_layers,
            false,
            &mut rng,
        );
        let lm_head = TrainableLinear {
            in_features: hidden_size,
            out_features: vocab_size,
            master_weights: embed_tokens.clone(),
            grad_weights: vec![0.0_f32; vocab_size * hidden_size],
        };
        let mut opt_sizes = vec![
            embed_tokens.len(),
            hidden_size,
            lm_head.master_weights.len(),
        ];
        let mut layers = Vec::with_capacity(num_layers);
        for _l_idx in 0..num_layers {
            layers.push(init_single_pretrain_layer(
                arch,
                hidden_size,
                num_layers,
                &mut rng,
                &mut opt_sizes,
            ));
        }
        let opt = AdamWOptimizer::new(AdamWConfig::default(), &opt_sizes);
        Ok(Self {
            arch,
            vocab_size,
            hidden_size,
            num_heads,
            embed_tokens,
            grad_embed_tokens: vec![0.0_f32; vocab_size * hidden_size],
            layers,
            final_norm: vec![1.0_f32; hidden_size],
            grad_final_norm: vec![0.0_f32; hidden_size],
            lm_head,
            opt,
        })
    }

    /// Zero all accumulated parameter gradients across embeddings, layers, final norm, and `lm_head`.
    pub fn zero_grad(&mut self) {
        self.grad_embed_tokens.fill(0.0);
        self.grad_final_norm.fill(0.0);
        self.lm_head.zero_grad();
        for layer in &mut self.layers {
            layer.zero_grad();
        }
    }

    /// Tie `embed_tokens` and `lm_head` gradients, clip by global `L2` norm, and execute one `AdamW` step.
    ///
    /// # Errors
    /// Returns [`JobError::Checkpoint`] if optimizer buffer counts mismatch.
    pub fn step_adamw(&mut self, learning_rate: f32) -> Result<f32, JobError> {
        for (de, dlm) in self
            .grad_embed_tokens
            .iter_mut()
            .zip(self.lm_head.grad_weights.iter_mut())
        {
            let combined = *de + *dlm;
            *de = combined;
            *dlm = combined;
        }
        let gnorm = {
            let mut mut_grads: Vec<&mut [f32]> = vec![
                &mut self.grad_embed_tokens,
                &mut self.grad_final_norm,
                &mut self.lm_head.grad_weights,
            ];
            for layer in &mut self.layers {
                mut_grads.push(&mut layer.grad_input_layernorm);
                for lin in [
                    &mut layer.q_proj,
                    &mut layer.k_proj,
                    &mut layer.v_proj,
                    &mut layer.o_proj,
                ] {
                    mut_grads.push(&mut lin.grad_weights);
                }
                mut_grads.push(&mut layer.grad_post_attention_layernorm);
                for lin in [
                    &mut layer.gate_proj,
                    &mut layer.up_proj,
                    &mut layer.down_proj,
                    &mut layer.router_gate,
                ] {
                    mut_grads.push(&mut lin.grad_weights);
                }
                for exp in &mut layer.experts {
                    for lin in [&mut exp.gate, &mut exp.up, &mut exp.down] {
                        mut_grads.push(&mut lin.grad_weights);
                    }
                }
            }
            clip_gradients_by_global_norm(&mut mut_grads, DEFAULT_MAX_GRAD_NORM).0
        };

        let effective_lr =
            mup_scaled_learning_rate(learning_rate, self.hidden_size, self.layers.len());
        let mut param_slices: Vec<&mut [f32]> = vec![
            &mut self.embed_tokens,
            &mut self.final_norm,
            &mut self.lm_head.master_weights,
        ];
        let mut grad_slices: Vec<&[f32]> = vec![
            &self.grad_embed_tokens,
            &self.grad_final_norm,
            &self.lm_head.grad_weights,
        ];
        for layer in &mut self.layers {
            param_slices.push(&mut layer.input_layernorm);
            grad_slices.push(&layer.grad_input_layernorm);
            for lin in [
                &mut layer.q_proj,
                &mut layer.k_proj,
                &mut layer.v_proj,
                &mut layer.o_proj,
            ] {
                param_slices.push(&mut lin.master_weights);
                grad_slices.push(&lin.grad_weights);
            }
            param_slices.push(&mut layer.post_attention_layernorm);
            grad_slices.push(&layer.grad_post_attention_layernorm);
            for lin in [
                &mut layer.gate_proj,
                &mut layer.up_proj,
                &mut layer.down_proj,
                &mut layer.router_gate,
            ] {
                param_slices.push(&mut lin.master_weights);
                grad_slices.push(&lin.grad_weights);
            }
            for exp in &mut layer.experts {
                for lin in [&mut exp.gate, &mut exp.up, &mut exp.down] {
                    param_slices.push(&mut lin.master_weights);
                    grad_slices.push(&lin.grad_weights);
                }
            }
        }
        self.opt
            .step(&mut param_slices, &grad_slices, effective_lr)
            .map_err(|e| JobError::Checkpoint(e.to_owned()))?;
        self.lm_head
            .master_weights
            .copy_from_slice(&self.embed_tokens);
        Ok(gnorm)
    }
}
