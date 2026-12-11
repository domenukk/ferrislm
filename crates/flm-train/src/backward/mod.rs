//! Wave 1 (`L74.C.3`) and Wave 2 (`L74.C.4`) training backward kernels, multi-target `LoRA`
//! GQA + `SwiGLU` layer backward/optimizer dispatchers (`L172.D.2`), and finite-difference checks.

use std::{fmt, sync::Arc};

use flm_common::LayerIdx;
pub use flm_ops::kernels::backward::*;
use flm_ops::kernels::rope::ROTARY_DIM;
use flm_quant::GROUP_SIZE;
use serde::{Deserialize, Serialize};

use crate::{
    optim::MIN_CLIP_DENOM_EPS,
    trainer::{
        DEFAULT_TINY_RMS_EPS, FrozenLinear4Bit, LoraAdapterGradients, LoraStepParams,
        TrainableLoraAdapter, usize_to_f32_bounded,
    },
};

/// Default central finite-difference step size $\epsilon = 10^{-3}$.
pub const DEFAULT_GRAD_CHECK_EPS: f32 = 1.0e-3;
/// Maximum absolute tolerance between analytical gradients and central finite differences (`2.5e-3`).
pub const GRAD_CHECK_MAX_ABS_TOLERANCE: f32 = 2.5e-3;
/// Canonical PEFT target module name for query projection (`q_proj`).
pub const TARGET_Q_PROJ: &str = "q_proj";
/// Canonical PEFT target module name for key projection (`k_proj`).
pub const TARGET_K_PROJ: &str = "k_proj";
/// Canonical PEFT target module name for value projection (`v_proj`).
pub const TARGET_V_PROJ: &str = "v_proj";
/// Canonical PEFT target module name for attention output projection (`o_proj`).
pub const TARGET_O_PROJ: &str = "o_proj";
/// Canonical PEFT target module name for `SwiGLU` gate projection (`gate_proj`).
pub const TARGET_GATE_PROJ: &str = "gate_proj";
/// Canonical PEFT target module name for `SwiGLU` up projection (`up_proj`).
pub const TARGET_UP_PROJ: &str = "up_proj";
/// Canonical PEFT target module name for `SwiGLU` down projection (`down_proj`).
pub const TARGET_DOWN_PROJ: &str = "down_proj";
/// Submodule path segment for attention projections (`self_attn`).
pub const SUBMODULE_SELF_ATTN: &str = "self_attn";
/// Submodule path segment for dense `SwiGLU` MLP projections (`mlp`).
pub const SUBMODULE_MLP: &str = "mlp";
/// Total number of standard multi-target `LoRA` projections per decoder layer (`7`).
pub const NUM_LORA_PROJECTION_TARGETS: usize = 7;
/// Default head dimension for [`MultiTargetLoraConfig`] (`16`).
pub const DEFAULT_LORA_HEAD_DIM: usize = 16;
/// Default rotary position embedding base frequency $\theta$ (`10_000.0`).
pub const DEFAULT_LORA_ROPE_THETA: f32 = 10_000.0;
/// Token chunk size for `lm_head` cross-entropy forward/backward (`32`).
pub const DEFAULT_LOSS_CHUNK_TOKENS: usize = 32;

pub mod arch;
mod dispatch;
mod variants;

pub use arch::{
    FrozenMoeExpert4Bit, GqaQueryMode, KdaDecayMode, KdaLayerParams, LoraAttentionVariant,
    LoraFfnVariant, LoraLayerArch, LoraRotaryMode, MoeLayerParams, NormGateActivation,
};
pub(crate) use dispatch::{
    gpu_lora_forward_and_backward_masked_with, gpu_lora_forward_hidden_with_tape_masked,
    gpu_lora_init_seeded, tiny_trainer_forward_and_backward_gpu, u32_targets_to_i32_labels,
};

const DOT_SUBMODULE_SEP: char = '.';
const DBG_BACKEND_CPU: &str = "BackwardBackend::Cpu";
const DBG_BACKEND_GPU: &str = "BackwardBackend::Gpu(..)";
const ERR_EMPTY_TARGETS: &str = "LoRA target_modules list must not be empty";
const ERR_STEP_COUNT_MISMATCH: &str = "LoraOptimizerMoments::step_adamw count mismatch";
const MIN_LORA_HEAD_DIM: usize = 2;
const MIN_HEAD_COUNT: usize = 1;
const NUM_CHECKPOINT_SLICES: usize = 6;

/// Closed enumeration of all 7 resident attention + `SwiGLU` MLP `LoRA` target projections (`L172.D.2`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum LoraProjectionTarget {
    /// Query projection (`self_attn.q_proj`).
    QProj,
    /// Key projection (`self_attn.k_proj`).
    KProj,
    /// Value projection (`self_attn.v_proj`).
    VProj,
    /// Attention output projection (`self_attn.o_proj`).
    OProj,
    /// `SwiGLU` gate projection (`mlp.gate_proj`).
    GateProj,
    /// `SwiGLU` up projection (`mlp.up_proj`).
    UpProj,
    /// `SwiGLU` down projection (`mlp.down_proj`).
    DownProj,
}

/// Canonical ordered array of all 7 supported [`LoraProjectionTarget`] modules.
pub const ALL_LORA_PROJECTION_TARGETS: [LoraProjectionTarget; NUM_LORA_PROJECTION_TARGETS] = [
    LoraProjectionTarget::QProj,
    LoraProjectionTarget::KProj,
    LoraProjectionTarget::VProj,
    LoraProjectionTarget::OProj,
    LoraProjectionTarget::GateProj,
    LoraProjectionTarget::UpProj,
    LoraProjectionTarget::DownProj,
];

impl LoraProjectionTarget {
    const fn meta(self) -> (usize, &'static str, &'static str) {
        match self {
            Self::QProj => (0, SUBMODULE_SELF_ATTN, TARGET_Q_PROJ),
            Self::KProj => (1, SUBMODULE_SELF_ATTN, TARGET_K_PROJ),
            Self::VProj => (2, SUBMODULE_SELF_ATTN, TARGET_V_PROJ),
            Self::OProj => (3, SUBMODULE_SELF_ATTN, TARGET_O_PROJ),
            Self::GateProj => (4, SUBMODULE_MLP, TARGET_GATE_PROJ),
            Self::UpProj => (5, SUBMODULE_MLP, TARGET_UP_PROJ),
            Self::DownProj => (6, SUBMODULE_MLP, TARGET_DOWN_PROJ),
        }
    }

    /// Return the canonical short PEFT module name (`"q_proj"`, `"k_proj"`, ...).
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        self.meta().2
    }

    /// Return the parent transformer block submodule (`"self_attn"` or `"mlp"`).
    #[must_use]
    pub const fn submodule_str(self) -> &'static str {
        self.meta().1
    }

    /// Return the dense slot index in `0..NUM_LORA_PROJECTION_TARGETS`.
    #[must_use]
    pub const fn slot_index(self) -> usize {
        self.meta().0
    }

    /// Return `(in_features, out_features)` for this projection given layer geometry.
    #[must_use]
    pub const fn io_dims(self, h: usize, kv: usize, inter: usize) -> (usize, usize) {
        match self {
            Self::QProj | Self::OProj => (h, h),
            Self::KProj | Self::VProj => (h, kv),
            Self::GateProj | Self::UpProj => (h, inter),
            Self::DownProj => (inter, h),
        }
    }

    /// Resolve a short (`"q_proj"`) or qualified (`"self_attn.q_proj"`) target name if valid.
    #[must_use]
    pub fn from_name(raw: &str) -> Option<Self> {
        let leaf = if let Some((_, s)) = raw.rsplit_once(DOT_SUBMODULE_SEP) {
            s
        } else {
            raw
        };
        ALL_LORA_PROJECTION_TARGETS
            .into_iter()
            .find(|c| c.as_str() == leaf)
    }

    /// Parse a short (`"q_proj"`) or qualified (`"self_attn.q_proj"`) target name.
    ///
    /// # Errors
    /// Returns an error if `raw` does not identify one of the 7 projections.
    pub fn parse(raw: &str) -> Result<Self, String> {
        Self::from_name(raw).ok_or_else(|| format!("unsupported LoRA target '{raw}'"))
    }

    /// Parse and deduplicate target module strings, preserving first-seen order.
    ///
    /// # Errors
    /// Returns an error if `names` is empty or any entry is unrecognized.
    pub fn parse_targets(names: &[String]) -> Result<Vec<Self>, String> {
        if names.is_empty() {
            return Err(ERR_EMPTY_TARGETS.to_owned());
        }
        let mut out = Vec::with_capacity(names.len());
        for raw in names {
            let parsed = Self::parse(raw)?;
            if !out.contains(&parsed) {
                out.push(parsed);
            }
        }
        Ok(out)
    }
}

/// Execution backend selector for `LoRA` backward and optimizer kernels (`L172.D.2`).
#[derive(Clone, Copy)]
pub enum BackwardBackend<'a> {
    /// Host CPU reference kernels (`*_cpu`).
    Cpu,
    /// Active `gpu-compute` device executing WGSL Wave 1 & Wave 2 backward kernels (`*_gpu`).
    Gpu(&'a Arc<dyn gpu_compute::ComputeDevice>),
}

impl fmt::Debug for BackwardBackend<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Cpu => DBG_BACKEND_CPU,
            Self::Gpu(_) => DBG_BACKEND_GPU,
        })
    }
}

/// Core transformer backbone dimensions for [`MultiTargetLoraConfig`] (`L172.D.2`, `L175.E.4`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct LoraModelDimensions {
    /// Number of transformer decoder layers.
    pub num_layers: usize,
    /// Hidden state dimension (multiple of [`GROUP_SIZE`] `= 64`).
    pub hidden_size: usize,
    /// `SwiGLU` intermediate dimension (multiple of [`GROUP_SIZE`] `= 64`).
    pub intermediate_size: usize,
    /// Vocabulary size.
    pub vocab_size: usize,
}

impl LoraModelDimensions {
    /// Construct [`LoraModelDimensions`] from transformer backbone dimensions.
    #[must_use]
    pub const fn new(
        num_layers: usize,
        hidden_size: usize,
        intermediate_size: usize,
        vocab_size: usize,
    ) -> Self {
        Self {
            num_layers,
            hidden_size,
            intermediate_size,
            vocab_size,
        }
    }
}

/// Configuration for [`crate::trainer::GpuLoraTrainer`].
#[derive(Debug, Clone, PartialEq)]
pub struct MultiTargetLoraConfig {
    /// Number of transformer decoder layers.
    pub num_layers: usize,
    /// Hidden state dimension (multiple of [`GROUP_SIZE`] `= 64`).
    pub hidden_size: usize,
    /// `SwiGLU` intermediate dimension (multiple of [`GROUP_SIZE`] `= 64`).
    pub intermediate_size: usize,
    /// Vocabulary size.
    pub vocab_size: usize,
    /// Number of query attention heads (`H_q`).
    pub num_q_heads: usize,
    /// Number of key/value attention heads (`H_kv`, divisor of `num_q_heads`).
    pub num_kv_heads: usize,
    /// `LoRA` bottleneck rank ($r$).
    pub lora_rank: usize,
    /// `LoRA` scaling factor ($\alpha / r$).
    pub lora_scale: f32,
    /// `RMSNorm` epsilon.
    pub rms_norm_eps: f32,
    /// Rotary embedding base frequency $\theta$.
    pub rope_theta: f32,
    /// Active `LoRA` target projections per decoder layer.
    pub target_modules: Vec<LoraProjectionTarget>,
    /// Default layer architecture (`GQA` / `MLA` / `KDA`, `RoPE` / `MRoPE`, `SwiGLU` / `GeLU` / `SiLU` / `SparseMoE`).
    pub default_arch: LoraLayerArch,
    /// Optional heterogeneous per-layer architectures (`len == num_layers` when non-empty).
    pub layer_archs: Vec<LoraLayerArch>,
}

impl MultiTargetLoraConfig {
    /// Create a [`MultiTargetLoraConfig`] targeting all 7 projections with derived head counts.
    #[must_use]
    pub fn new(dims: LoraModelDimensions, lora_rank: usize, lora_scale: f32) -> Self {
        let qh = dims
            .hidden_size
            .div_euclid(
                DEFAULT_LORA_HEAD_DIM
                    .min(dims.hidden_size)
                    .max(MIN_LORA_HEAD_DIM),
            )
            .max(MIN_HEAD_COUNT);
        Self {
            num_layers: dims.num_layers,
            hidden_size: dims.hidden_size,
            intermediate_size: dims.intermediate_size,
            vocab_size: dims.vocab_size,
            num_q_heads: qh,
            num_kv_heads: qh,
            lora_rank,
            lora_scale,
            rms_norm_eps: DEFAULT_TINY_RMS_EPS,
            rope_theta: DEFAULT_LORA_ROPE_THETA,
            target_modules: ALL_LORA_PROJECTION_TARGETS.to_vec(),
            default_arch: LoraLayerArch::default(),
            layer_archs: Vec::new(),
        }
    }

    /// Override `(num_q_heads, num_kv_heads)` for Grouped-Query Attention (`GQA`).
    #[must_use]
    pub const fn with_heads(mut self, num_q_heads: usize, num_kv_heads: usize) -> Self {
        self.num_q_heads = num_q_heads;
        self.num_kv_heads = num_kv_heads;
        self
    }

    /// Override the active [`LoraProjectionTarget`] list.
    #[must_use]
    pub fn with_targets(mut self, targets: Vec<LoraProjectionTarget>) -> Self {
        self.target_modules = targets;
        self
    }

    /// Override the uniform [`LoraLayerArch`] applied to every layer when `layer_archs` is empty.
    #[must_use]
    pub const fn with_arch(mut self, arch: LoraLayerArch) -> Self {
        self.default_arch = arch;
        self
    }

    /// Override heterogeneous per-layer [`LoraLayerArch`] descriptors (`len == num_layers`).
    #[must_use]
    pub fn with_layer_archs(mut self, archs: Vec<LoraLayerArch>) -> Self {
        self.layer_archs = archs;
        self
    }

    /// Resolve the [`LoraLayerArch`] active on decoder layer `layer_idx`.
    #[must_use]
    pub fn arch_for_layer(&self, layer_idx: usize) -> LoraLayerArch {
        self.layer_archs
            .get(layer_idx)
            .copied()
            .unwrap_or(self.default_arch)
    }

    /// Per-head dimension `hidden_size / num_q_heads`.
    #[must_use]
    pub const fn head_dim(&self) -> usize {
        match self.hidden_size.checked_div(self.num_q_heads).as_ref() {
            Some(&d) => d,
            None => 0,
        }
    }

    /// Key/value projection output dimension `num_kv_heads * head_dim`.
    #[must_use]
    pub const fn kv_dim(&self) -> usize {
        self.num_kv_heads.saturating_mul(self.head_dim())
    }

    /// Even rotary dimension `<= head_dim` (`<= ROTARY_DIM`).
    #[must_use]
    pub fn rotary_dim(&self) -> usize {
        ROTARY_DIM.min(self.head_dim()) & !1
    }

    fn gqa_spec(&self, seq_len: usize) -> GqaBackwardSpec {
        let hd = self.head_dim();
        GqaBackwardSpec {
            seq_len,
            num_q_heads: self.num_q_heads,
            num_kv_heads: self.num_kv_heads,
            head_dim: hd,
            scale: 1.0_f32 / usize_to_f32_bounded(hd).max(1.0).sqrt(),
            softcap: 0.0,
            sliding_window: 0,
        }
    }

    /// Validate all structural invariants required by 4-bit transposed QMM, RoPE/MRoPE, MLA, KDA, GQA, and MoE kernels.
    ///
    /// # Errors
    /// Returns an error if any dimension invariant is violated.
    pub fn validate(&self) -> Result<(), String> {
        let aligned = |d: usize| d >= GROUP_SIZE && d.is_multiple_of(GROUP_SIZE);
        let (qh, kvh, hd) = (self.num_q_heads, self.num_kv_heads, self.head_dim());
        let q_ok =
            qh > 0 && kvh > 0 && qh.is_multiple_of(kvh) && self.hidden_size.is_multiple_of(qh);
        let pos = self.num_layers > 0 && self.vocab_size > 0 && self.lora_rank > 0;
        let arch_len_ok = self.layer_archs.is_empty() || self.layer_archs.len() == self.num_layers;
        let ok = pos
            && arch_len_ok
            && !self.target_modules.is_empty()
            && aligned(self.hidden_size)
            && aligned(self.intermediate_size)
            && q_ok
            && hd >= 2
            && hd.is_multiple_of(2);
        if !ok {
            return Err(format!("invalid MultiTargetLoraConfig: {self:?}"));
        }
        for l in 0..self.num_layers {
            self.arch_for_layer(l).validate(self)?;
        }
        Ok(())
    }
}

/// Per-layer frozen 4-bit projections, optional `KDA` / `MoE` parameters, and `LoRA` adapter index table (`L172.D.2`, `L179.D`).
#[derive(Debug, Clone)]
pub struct MultiTargetLayerWeights {
    /// Zero-based decoder layer index.
    pub layer_idx: LayerIdx,
    /// Architecture descriptor active on this layer.
    pub layer_arch: LoraLayerArch,
    /// Pre-attention `RMSNorm` scale (`[hidden_size]`).
    pub input_layernorm: Vec<f32>,
    /// Post-attention `RMSNorm` scale (`[hidden_size]`).
    pub post_attention_layernorm: Vec<f32>,
    /// Frozen 4-bit projections ordered by [`LoraProjectionTarget::slot_index`].
    pub projections: [FrozenLinear4Bit; NUM_LORA_PROJECTION_TARGETS],
    /// Optional global adapter index for each [`LoraProjectionTarget`].
    pub adapter_slots: [Option<usize>; NUM_LORA_PROJECTION_TARGETS],
    /// Optional auxiliary parameters when `layer_arch.attention` is [`LoraAttentionVariant::Kda`].
    pub kda_params: Option<KdaLayerParams>,
    /// Optional router and frozen 4-bit routed expert parameters when `layer_arch.ffn` is [`LoraFfnVariant::SparseMoe`].
    pub moe_params: Option<MoeLayerParams>,
}

fn pick_target_slot<T>(
    [q, k, v, o, gate, up, down]: [T; NUM_LORA_PROJECTION_TARGETS],
    target: LoraProjectionTarget,
) -> T {
    match target {
        LoraProjectionTarget::QProj => q,
        LoraProjectionTarget::KProj => k,
        LoraProjectionTarget::VProj => v,
        LoraProjectionTarget::OProj => o,
        LoraProjectionTarget::GateProj => gate,
        LoraProjectionTarget::UpProj => up,
        LoraProjectionTarget::DownProj => down,
    }
}

impl MultiTargetLayerWeights {
    /// Borrow the frozen 4-bit projection corresponding to `target`.
    #[must_use]
    pub fn projection(&self, target: LoraProjectionTarget) -> &FrozenLinear4Bit {
        pick_target_slot(self.projections.each_ref(), target)
    }

    /// Mutably borrow the frozen 4-bit projection corresponding to `target`.
    #[must_use]
    pub fn projection_mut(&mut self, target: LoraProjectionTarget) -> &mut FrozenLinear4Bit {
        pick_target_slot(self.projections.each_mut(), target)
    }

    /// Look up the attached `LoRA` adapter index for `target`, if active.
    #[must_use]
    pub fn adapter_idx(&self, target: LoraProjectionTarget) -> Option<usize> {
        let i = target.slot_index();
        self.adapter_slots.get(i).copied().flatten()
    }
}

/// First and second `AdamW` moment buffers for [`TrainableLoraAdapter`]s (`L172.D.2`).
#[derive(Debug, Clone)]
pub struct LoraOptimizerMoments {
    /// First moment for `lora_a` per adapter.
    pub m_a: Vec<Vec<f32>>,
    /// Second moment for `lora_a` per adapter.
    pub v_a: Vec<Vec<f32>>,
    /// First moment for `lora_b` per adapter.
    pub m_b: Vec<Vec<f32>>,
    /// Second moment for `lora_b` per adapter.
    pub v_b: Vec<Vec<f32>>,
    /// Completed 1-based step counter per adapter.
    pub adam_steps: Vec<usize>,
}

fn run_adamw(
    bk: BackwardBackend<'_>,
    param: &mut [f32],
    (mom_m, mom_v): (&mut [f32], &mut [f32]),
    grad: &[f32],
    hp: AdamWStepHyperParams,
) -> Result<(), String> {
    match bk {
        BackwardBackend::Cpu => adamw_step_cpu(param, mom_m, mom_v, grad, hp),
        BackwardBackend::Gpu(dev) => adamw_step_gpu(dev, param, mom_m, mom_v, grad, hp),
    }
    .map_err(|e| e.to_string())
}

impl LoraOptimizerMoments {
    /// Allocate zero-initialized `AdamW` moment buffers matching `adapters`.
    #[must_use]
    pub fn new(adapters: &[TrainableLoraAdapter]) -> Self {
        let za = |a: &TrainableLoraAdapter| vec![0.0_f32; a.lora_a.len()];
        let zb = |a: &TrainableLoraAdapter| vec![0.0_f32; a.lora_b.len()];
        Self {
            m_a: adapters.iter().map(za).collect(),
            v_a: adapters.iter().map(za).collect(),
            m_b: adapters.iter().map(zb).collect(),
            v_b: adapters.iter().map(zb).collect(),
            adam_steps: vec![0_usize; adapters.len()],
        }
    }

    /// Execute global norm reduction (`global_norm_gpu`/`cpu`) and `AdamW` (`adamw_step_gpu`/`cpu`).
    ///
    /// # Errors
    /// Returns an error if buffer lengths mismatch or GPU kernel execution fails.
    pub fn step_adamw(
        &mut self,
        bk: BackwardBackend<'_>,
        adapters: &mut [TrainableLoraAdapter],
        grads: &[LoraAdapterGradients],
        sp: LoraStepParams,
    ) -> Result<f32, String> {
        let n = adapters.len();
        if n != grads.len() || n != self.adam_steps.len() {
            return Err(ERR_STEP_COUNT_MISMATCH.to_owned());
        }
        let flat: Vec<f32> = grads
            .iter()
            .flat_map(|g| g.d_lora_a.iter().chain(&g.d_lora_b))
            .copied()
            .collect();
        let gnorm = match (flat.is_empty(), bk) {
            (true, _) => 0.0_f32,
            (false, BackwardBackend::Cpu) => global_norm_cpu(&flat),
            (false, BackwardBackend::Gpu(d)) => {
                global_norm_gpu(d, &flat).map_err(|e| e.to_string())?
            }
        };
        let clip = sp.max_grad_norm > 0.0 && gnorm > sp.max_grad_norm;
        let grad_scale = if clip {
            sp.max_grad_norm / (gnorm + MIN_CLIP_DENOM_EPS)
        } else {
            1.0
        };
        let c = sp.adamw;
        let base_hp = AdamWStepHyperParams {
            lr: sp.lr,
            beta1: c.beta1,
            beta2: c.beta2,
            eps: c.eps,
            weight_decay: c.weight_decay,
            step: 0,
            grad_scale,
        };
        let ma_pair = self.m_a.iter_mut().zip(&mut self.v_a);
        let all_moments = ma_pair.zip(self.m_b.iter_mut().zip(&mut self.v_b));
        for (((ad, gr), ((ma, va), (mb, vb))), st) in adapters
            .iter_mut()
            .zip(grads)
            .zip(all_moments)
            .zip(&mut self.adam_steps)
        {
            *st = st.saturating_add(1);
            let step = u32::try_from(*st).map_err(|e| format!("step overflow: {e}"))?;
            let hp = AdamWStepHyperParams { step, ..base_hp };
            run_adamw(bk, &mut ad.lora_a, (ma, va), &gr.d_lora_a, hp)?;
            run_adamw(bk, &mut ad.lora_b, (mb, vb), &gr.d_lora_b, hp)?;
        }
        Ok(gnorm)
    }

    /// Restore `LoRA` master weights and `AdamW` moments from parallel checkpoint slices.
    pub fn restore_slices(
        &mut self,
        ads: &mut [TrainableLoraAdapter],
        [la, lb, ma, va, mb, vb]: [&[Vec<f32>]; NUM_CHECKPOINT_SLICES],
        steps: &[usize],
    ) {
        let cp_v = |d: &mut Vec<f32>, s: &Vec<f32>| {
            if d.len() == s.len() {
                d.clone_from(s);
            }
        };
        for ((a, sa), sb) in ads.iter_mut().zip(la).zip(lb) {
            cp_v(&mut a.lora_a, sa);
            cp_v(&mut a.lora_b, sb);
        }
        let dsts = [&mut self.m_a, &mut self.v_a, &mut self.m_b, &mut self.v_b];
        for (mv, sv) in dsts.into_iter().zip([ma, va, mb, vb]) {
            for (d, s) in mv.iter_mut().zip(sv) {
                cp_v(d, s);
            }
        }
        for (d, &s) in self.adam_steps.iter_mut().zip(steps) {
            *d = s;
        }
    }
}

/// Compute the central finite-difference gradient `(f(x + eps * e_i) - f(x - eps * e_i)) / (2 * eps)`.
#[must_use]
pub fn central_finite_difference_grad<F>(x: &[f32], eps: f32, mut eval_scalar_loss: F) -> Vec<f32>
where
    F: FnMut(&[f32]) -> f32,
{
    let (mut perturbed, mut num_grad, inv_two_eps) =
        (x.to_vec(), Vec::with_capacity(x.len()), 1.0 / (2.0 * eps));
    let set_at = |buf: &mut [f32], i: usize, val: f32| {
        if let Some(s) = buf.get_mut(i) {
            *s = val;
        }
    };
    for (i, &orig) in x.iter().enumerate() {
        set_at(&mut perturbed, i, orig + eps);
        let loss_plus = eval_scalar_loss(&perturbed);
        set_at(&mut perturbed, i, orig - eps);
        let loss_minus = eval_scalar_loss(&perturbed);
        set_at(&mut perturbed, i, orig);
        num_grad.push((loss_plus - loss_minus) * inv_two_eps);
    }
    num_grad
}

/// Return the maximum elementwise absolute difference `max_i |a_i - b_i|`.
#[must_use]
pub fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| (x - y).abs())
        .fold(0.0_f32, f32::max)
}

#[cfg(test)]
mod tests;
