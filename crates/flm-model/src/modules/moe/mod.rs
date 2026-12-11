//! Mixture of Experts (`MoE`) block with group routing, gathered expert execution, and ungated shared
//! expert.

use flm_ops::kernels::{elementwise::swiglu_cpu, norm_lowrank_gated::clamped_swiglu_cpu};

use crate::{
    constants::{
        NUM_EXPERTS_PER_TOK, ROUTED_SCALING_FACTOR, ROUTING_EPS_DENOMINATOR, ROUTING_NUM_GROUPS,
        ROUTING_TOPK_GROUPS, SHARED_EXPERT_INTERMEDIATE_SIZE,
    },
    modules::linear::QuantLinear,
};

const ERR_EMPTY_EXPERTS: &str = "MoeBlock requires at least one routed expert";
const ERR_ZERO_HIDDEN_SIZE: &str = "MoeBlock hidden_size must be non-zero";
const ERR_ZERO_INTERMEDIATE_SIZE: &str = "MoeBlock moe_intermediate_size must be non-zero";
const ERR_ROUTER_GATE_WEIGHT_LEN_MISMATCH: &str = "Router gate_weight length mismatch";
const ERR_ROUTER_EXPERT_BIAS_LEN_MISMATCH: &str = "Router expert_bias length mismatch";
const ERR_EXPERT_COUNT_EXCEEDS_CSR_CAPACITY: &str = "Expert count exceeds CSR scratch capacity";

pub mod banked;
pub mod batch;
pub mod bundle;
pub mod csr;
pub mod kquant_dispatch;
pub mod policy;
pub mod record;
pub mod scratch;
pub use banked::*;
pub use batch::*;
pub use bundle::ExpertBundle;
pub use csr::*;
pub use kquant_dispatch::{
    kquant_stacked_expert_stride_words, record_gather_qmv_kquant, record_swiglu_down_kquant,
};
pub use policy::*;
pub use record::*;
pub use scratch::{
    ExpertScratch, ExpertStack, MAX_EXPERTS, MAX_STACK_EXPERTS, MAX_STACK_HIDDEN,
    MAX_STACK_INTERMEDIATE, MAX_STACK_ROUTING_GROUPS, MAX_STACK_TOP_K, MoeBatchScratch, MoeScratch,
    MoeScratchDims, MoeScratchMode, RouteStack, RouterScratch, RoutingScratch, SharedMoeScratch,
    TokenSlotAssignment,
};

thread_local! {
    #[cfg_attr(target_os = "android", expect(clippy::missing_const_for_thread_local, reason = "rust-clippy#13422: std::thread_local! os::Storage false-positive on const init"))]
    static SINGLE_TOKEN_TOPK_OUT: std::cell::RefCell<Vec<f32>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

pub(super) fn warm_single_token_topk_out(total_out: usize) {
    SINGLE_TOKEN_TOPK_OUT.with(|cell| {
        let mut topk_out = cell.borrow_mut();
        if topk_out.len() < total_out {
            topk_out.resize(total_out, 0.0);
        }
    });
}

/// Minimum number of experts where GPU radix-select MoE top-k is selected over bitonic sort (`L148.A.2`).
pub const MOE_TOPK_GPU_MIN_EXPERTS: usize = 256;

/// Router hyper-parameters (`top_k`, `n_group`, `topk_group`, `routed_scaling`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RouterParams {
    /// Experts to activate per token.
    pub top_k: usize,
    /// Number of routing groups.
    pub n_group: usize,
    /// Groups kept before per-expert top-K.
    pub topk_group: usize,
    /// Scale applied to routing weights.
    pub routed_scaling: f32,
}
/// Routing cutoff policy for `MoE` expert selection.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub enum MoeRoutingPolicy {
    /// Default exact Top-k routing.
    #[default]
    ExactTopK,
    /// Confidence-thresholded Top-p routing.
    NucleusTopP {
        /// Cumulative probability mass threshold.
        p: f32,
        /// Minimum experts retained per token.
        k_min: usize,
    },
}
struct GroupStack {
    scores: [f32; MAX_STACK_ROUTING_GROUPS],
    order: [usize; MAX_STACK_ROUTING_GROUPS],
}
type ExpertBuffers<'a> = (&'a mut [f32], &'a mut [f32], &'a mut [f32], &'a mut [f32]);
struct RouterStack {
    raw: [f32; MAX_STACK_EXPERTS],
    sel: [f32; MAX_STACK_EXPERTS],
    ord: [usize; MAX_STACK_EXPERTS],
    groups: GroupStack,
}
impl RouterStack {
    const fn new() -> Self {
        Self {
            raw: [0.0f32; MAX_STACK_EXPERTS],
            sel: [0.0f32; MAX_STACK_EXPERTS],
            ord: [0usize; MAX_STACK_EXPERTS],
            groups: GroupStack {
                scores: [0.0f32; MAX_STACK_ROUTING_GROUPS],
                order: [0usize; MAX_STACK_ROUTING_GROUPS],
            },
        }
    }
}
/// Heap-allocated field storage for [`MoeBlock`], keeping [`crate::MlpModule`] pointer-sized (`16 B`).
#[derive(Debug, Clone)]
pub struct MoeBlockFields {
    /// Hidden dimension.
    pub hidden_size: usize,
    /// Number of routed experts.
    pub num_experts: usize,
    /// Routed experts activated per token.
    pub top_k: usize,
    /// Intermediate size of routed experts.
    pub moe_intermediate_size: usize,
    /// Scaling factor for routed expert weights.
    pub routed_scaling: f32,
    /// Number of router expert groups.
    pub n_group: usize,
    /// Number of top groups selected by router.
    pub topk_group: usize,
    /// Whether router uses softmax top-k.
    pub is_softmax_routing: bool,
    /// Whether selected top-k routing weights are re-normalized by their sum (`norm_topk_prob`).
    pub norm_topk: bool,
    /// Router gate weights.
    pub gate_weight: Vec<f32>,
    /// Router expert selection bias (`DeepSeek` post-sigmoid `exp_probs_b.bias`).
    pub expert_bias: Vec<f32>,
    /// Optional additive linear router bias (`gpt-oss` `ffn_gate_inp.bias`), added to raw logits before top-k & softmax.
    pub router_bias: Option<Vec<f32>>,
    /// Resident shared expert up projection.
    pub shared_up_proj: QuantLinear,
    /// Resident shared expert gate projection.
    pub shared_gate_proj: QuantLinear,
    /// Resident shared expert down projection.
    pub shared_down_proj: QuantLinear,
    /// Optional `LoRA` adapter for shared expert up projection.
    pub shared_up_lora: Option<crate::modules::lora::LoraDelta>,
    /// Optional `LoRA` adapter for shared expert gate projection.
    pub shared_gate_lora: Option<crate::modules::lora::LoraDelta>,
    /// Optional `LoRA` adapter for shared expert down projection.
    pub shared_down_lora: Option<crate::modules::lora::LoraDelta>,
    /// Optional paged per-expert and router gate `LoRA` bank (`L119.B.1`).
    pub paged_lora_bank: Option<crate::modules::lora::PagedExpertLoraBank>,
    /// Optional sigmoid scalar gate vector.
    pub shared_expert_gate: Option<Vec<f32>>,
    /// Stacked or resident routed expert bundles.
    pub experts: Vec<ExpertBundle>,
    /// Layer index.
    pub layer_id: flm_common::LayerIdx,
    /// Dynamic Top-p expert routing policy.
    pub routing_spec: RoutingSpec,
    /// Residency-aware cold-tail bucket pruning policy.
    pub prefill_tail_policy: PrefillTailPolicy,
    /// Hybrid CPU/GPU cold-expert execution policy (`L110.D.1`).
    pub hybrid_execution_policy: flm_stream::HybridMoeExecutionPolicy,
    /// Optional Class S streaming residency context.
    pub streaming_context: Option<SharedMoeStreamingContext>,
    /// Optional `SwiGLU` clamping limit (`0.0` = disabled; `> 0.0` clamps `gate = min(gate, limit)`, `up = clamp(up, -limit, limit)`).
    pub swiglu_limit: f32,
    /// Strongly-typed gated MLP activation variant (`Standard`, `Clamped`, or `gpt-oss` `OaiSwiglu`).
    pub swiglu_variant: flm_common::spec::SwigluVariant,
    pub(super) scratch: SharedMoeScratch,
}

/// `MoE` Block routing and expert execution.
#[derive(Debug, Clone)]
pub struct MoeBlock(Box<MoeBlockFields>);

impl core::ops::Deref for MoeBlock {
    type Target = MoeBlockFields;
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl core::ops::DerefMut for MoeBlock {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.0
    }
}

impl MoeBlock {
    /// Create a new `MoE` Block.
    /// # Errors
    /// Returns [`flm_common::Error::Config`] if dimensions or router weights are invalid.
    pub fn new(
        gate_weight: Vec<f32>,
        expert_bias: Vec<f32>,
        shared_up_proj: QuantLinear,
        shared_gate_proj: QuantLinear,
        shared_down_proj: QuantLinear,
        experts: Vec<ExpertBundle>,
    ) -> flm_common::Result<Self> {
        let num_experts = experts.len();
        let Some(first_expert) = experts.first() else {
            return Err(flm_common::Error::Config(ERR_EMPTY_EXPERTS.to_owned()));
        };
        let hidden_size = if shared_up_proj.in_features > 0 {
            shared_up_proj.in_features
        } else {
            first_expert.up_proj.in_features
        };
        if hidden_size == 0 {
            return Err(flm_common::Error::Config(ERR_ZERO_HIDDEN_SIZE.to_owned()));
        }
        let moe_intermediate_size = first_expert.up_proj.out_features;
        if moe_intermediate_size == 0 {
            return Err(flm_common::Error::Config(
                ERR_ZERO_INTERMEDIATE_SIZE.to_owned(),
            ));
        }
        let top_k = NUM_EXPERTS_PER_TOK.min(num_experts);

        if gate_weight.len() != num_experts * hidden_size {
            return Err(flm_common::Error::Config(
                ERR_ROUTER_GATE_WEIGHT_LEN_MISMATCH.to_owned(),
            ));
        }
        let expert_bias = if expert_bias.is_empty() && num_experts > 0 {
            vec![0.0f32; num_experts]
        } else {
            if expert_bias.len() != num_experts {
                return Err(flm_common::Error::Config(
                    ERR_ROUTER_EXPERT_BIAS_LEN_MISMATCH.to_owned(),
                ));
            }
            expert_bias
        };

        let scratch = Self::build_scratch(
            num_experts,
            top_k,
            ROUTING_NUM_GROUPS,
            moe_intermediate_size.max(shared_gate_proj.out_features),
            hidden_size,
        );
        Ok(Self(Box::new(MoeBlockFields {
            hidden_size,
            num_experts,
            top_k,
            moe_intermediate_size,
            routed_scaling: ROUTED_SCALING_FACTOR,
            n_group: ROUTING_NUM_GROUPS,
            topk_group: ROUTING_TOPK_GROUPS,
            is_softmax_routing: false,
            norm_topk: true,
            gate_weight,
            expert_bias,
            router_bias: None,
            shared_up_proj,
            shared_gate_proj,
            shared_down_proj,
            shared_up_lora: None,
            shared_gate_lora: None,
            shared_down_lora: None,
            paged_lora_bank: None,
            shared_expert_gate: None,
            experts,
            layer_id: flm_common::LayerIdx::new(0),
            routing_spec: RoutingSpec::default_class_r(),
            prefill_tail_policy: PrefillTailPolicy::disabled(),
            hybrid_execution_policy: flm_stream::HybridMoeExecutionPolicy::new(),
            streaming_context: None,
            swiglu_limit: 0.0,
            swiglu_variant: flm_common::spec::SwigluVariant::Standard,
            scratch,
        })))
    }

    /// Create a zero-initialized `MoE` block.
    #[must_use]
    pub fn zeros(
        hidden_size: usize,
        moe_intermediate_size: usize,
        num_experts: usize,
        top_k: usize,
    ) -> Self {
        let mut experts = Vec::with_capacity(num_experts);
        for i in 0..num_experts {
            experts.push(ExpertBundle::new(
                i,
                QuantLinear::zeros(hidden_size, moe_intermediate_size),
                QuantLinear::zeros(hidden_size, moe_intermediate_size),
                QuantLinear::zeros(moe_intermediate_size, hidden_size),
            ));
        }
        let scratch = Self::build_scratch(
            num_experts,
            top_k,
            ROUTING_NUM_GROUPS,
            moe_intermediate_size.max(SHARED_EXPERT_INTERMEDIATE_SIZE),
            hidden_size,
        );
        Self(Box::new(MoeBlockFields {
            hidden_size,
            num_experts,
            top_k,
            moe_intermediate_size,
            routed_scaling: ROUTED_SCALING_FACTOR,
            n_group: ROUTING_NUM_GROUPS,
            topk_group: ROUTING_TOPK_GROUPS,
            is_softmax_routing: false,
            norm_topk: true,
            gate_weight: vec![0.0f32; num_experts * hidden_size],
            expert_bias: vec![0.0f32; num_experts],
            router_bias: None,
            shared_up_proj: QuantLinear::zeros(hidden_size, SHARED_EXPERT_INTERMEDIATE_SIZE),
            shared_gate_proj: QuantLinear::zeros(hidden_size, SHARED_EXPERT_INTERMEDIATE_SIZE),
            shared_down_proj: QuantLinear::zeros(SHARED_EXPERT_INTERMEDIATE_SIZE, hidden_size),
            shared_up_lora: None,
            shared_gate_lora: None,
            shared_down_lora: None,
            paged_lora_bank: None,
            shared_expert_gate: None,
            experts,
            layer_id: flm_common::LayerIdx::new(0),
            routing_spec: RoutingSpec::default_class_r(),
            prefill_tail_policy: PrefillTailPolicy::disabled(),
            hybrid_execution_policy: flm_stream::HybridMoeExecutionPolicy::new(),
            streaming_context: None,
            swiglu_limit: 0.0,
            swiglu_variant: flm_common::spec::SwigluVariant::Standard,
            scratch,
        }))
    }

    /// Configure the [`flm_stream::HybridMoeExecutionPolicy`] for cold expert execution (`L110.D.1`).
    #[must_use]
    pub fn with_hybrid_execution_policy(
        mut self,
        policy: flm_stream::HybridMoeExecutionPolicy,
    ) -> Self {
        self.hybrid_execution_policy = policy;
        self
    }

    /// Execute a decode or small-batch forward step using [`flm_stream::HybridMoeExecutionPolicy`] (`L110.D.1`).
    ///
    /// # Errors
    /// Returns [`flm_stream::StreamError`] if cold expert CPU QMV evaluation fails.
    pub fn forward_hybrid_cold_moe(
        &self,
        x_batch: &[f32],
        num_tokens: usize,
        residency: &mut flm_stream::ResidencyManager,
        tracker: &mut flm_stream::EwmaPromotionTracker,
        out_batch: &mut [f32],
    ) -> flm_stream::Result<flm_stream::HybridMoeStepTelemetry> {
        forward_hybrid_cold_moe_impl(self, x_batch, num_tokens, residency, tracker, out_batch)
    }

    /// Attach optional `LoRA` adapters to the resident shared expert projections.
    pub fn set_shared_loras(
        &mut self,
        up_lora: Option<crate::modules::lora::LoraDelta>,
        gate_lora: Option<crate::modules::lora::LoraDelta>,
        down_lora: Option<crate::modules::lora::LoraDelta>,
    ) {
        self.shared_up_lora = up_lora;
        self.shared_gate_lora = gate_lora;
        self.shared_down_lora = down_lora;
    }

    /// Attach an optional [`crate::modules::lora::PagedExpertLoraBank`] for router gate and routed expert `LoRA`.
    pub fn set_paged_lora_bank(&mut self, bank: Option<crate::modules::lora::PagedExpertLoraBank>) {
        self.paged_lora_bank = bank;
    }

    /// Returns `true` if any shared expert projection, router gate, or paged routed expert has an active `LoRA` delta adapter.
    #[must_use]
    pub fn has_active_lora(&self) -> bool {
        self.shared_up_lora.is_some()
            || self.shared_gate_lora.is_some()
            || self.shared_down_lora.is_some()
            || self.paged_lora_bank.as_ref().is_some_and(|bank| {
                bank.router_gate_lora.rank > 0 || bank.expert_adapters.iter().any(|a| a.rank > 0)
            })
    }

    /// Returns the effective [`flm_common::spec::SwigluVariant`] respecting legacy `swiglu_limit`.
    #[must_use]
    pub fn effective_swiglu_variant(&self) -> flm_common::spec::SwigluVariant {
        if self.swiglu_variant.is_custom() {
            self.swiglu_variant
        } else if self.swiglu_limit > 0.0 {
            flm_common::spec::SwigluVariant::Clamped {
                limit: self.swiglu_limit,
            }
        } else {
            flm_common::spec::SwigluVariant::Standard
        }
    }

    /// Returns `true` if any routed expert carries additive projection biases (`gpt-oss`).
    #[must_use]
    pub fn has_expert_biases(&self) -> bool {
        self.experts
            .iter()
            .any(|e| e.up_bias.is_some() || e.gate_bias.is_some() || e.down_bias.is_some())
    }

    /// Returns `true` if all routed experts hold native compact `MXFP4` weights.
    #[must_use]
    pub fn is_mxfp4_experts(&self) -> bool {
        !self.experts.is_empty() && self.experts.iter().all(ExpertBundle::is_mxfp4)
    }

    /// Compute router logits: $\text{logits} = W_{\text{gate}} @ x + b_{\text{router}}$.
    ///
    /// # Panics
    /// Panics if `x.len != self.hidden_size` or `logits.len != self.num_experts`.
    pub fn compute_router_logits(&self, x: &[f32], logits: &mut [f32]) {
        assert_eq!(x.len(), self.hidden_size);
        assert_eq!(logits.len(), self.num_experts);

        for (logit, row) in logits
            .iter_mut()
            .zip(self.gate_weight.chunks_exact(self.hidden_size))
        {
            *logit = flm_simd::dot_f32(x, row);
        }
        if let Some(ref rb) = self.router_bias {
            for (logit, &b) in logits.iter_mut().zip(rb.iter()) {
                *logit += b;
            }
        }
        if let Some(ref bank) = self.paged_lora_bank {
            bank.router_gate_lora.apply(x, logits);
        }
    }

    fn mask_unselected_groups(
        select_scores: &mut [f32],
        n_group: usize,
        topk_group: usize,
        experts_per_group: usize,
        group_scores: &mut [f32],
        group_indices: &mut [usize],
    ) {
        for (i, idx) in group_indices.iter_mut().enumerate() {
            *idx = i;
        }

        for (g, g_score) in group_scores.iter_mut().enumerate() {
            let base = g * experts_per_group;
            let mut top1 = f32::NEG_INFINITY;
            let mut top2 = f32::NEG_INFINITY;
            for i in 0..experts_per_group {
                if let Some(&v) = select_scores.get(base + i) {
                    if v > top1 {
                        top2 = top1;
                        top1 = v;
                    } else if v > top2 {
                        top2 = v;
                    }
                }
            }
            *g_score = if top2.is_finite() { top1 + top2 } else { top1 };
        }

        group_indices.sort_by(|&a, &b| {
            let sa = group_scores.get(a).copied().unwrap_or(f32::NEG_INFINITY);
            let sb = group_scores.get(b).copied().unwrap_or(f32::NEG_INFINITY);
            sb.partial_cmp(&sa).unwrap_or(std::cmp::Ordering::Equal)
        });

        let kept_groups = group_indices.get(0..topk_group).unwrap_or(&[]);
        for g in 0..n_group {
            if !kept_groups.contains(&g) {
                let base = g * experts_per_group;
                for i in 0..experts_per_group {
                    if let Some(s) = select_scores.get_mut(base + i) {
                        *s = f32::NEG_INFINITY;
                    }
                }
            }
        }
    }

    /// Select top-$K$ experts and compute normalized routing weights into caller-supplied slices.
    pub fn select_experts_into(
        logits: &[f32],
        bias: Option<&[f32]>,
        top_k: usize,
        n_group: usize,
        topk_group: usize,
        routed_scaling: f32,
        (out_indices, out_weights): (&mut [usize], &mut [f32]),
    ) {
        let mut scratch = RouterScratch::for_dims(logits.len(), n_group, top_k);
        let params = RouterParams {
            top_k,
            n_group,
            topk_group,
            routed_scaling,
        };
        Self::select_experts_with_scratch(
            logits,
            bias,
            params,
            out_indices,
            out_weights,
            &mut scratch,
        );
    }
    /// [`MoeBlock::select_experts_into`] using caller-supplied `scratch`.
    pub fn select_experts_with_scratch(
        logits: &[f32],
        bias: Option<&[f32]>,
        params: RouterParams,
        out_indices: &mut [usize],
        out_weights: &mut [f32],
        scratch: &mut RouterScratch,
    ) {
        Self::select_experts_with_norm_topk_scratch(
            logits,
            bias,
            params,
            true,
            out_indices,
            out_weights,
            scratch,
        );
    }

    /// [`MoeBlock::select_experts_with_scratch`] with explicit `norm_topk` control.
    pub fn select_experts_with_norm_topk_scratch(
        logits: &[f32],
        bias: Option<&[f32]>,
        params: RouterParams,
        norm_topk: bool,
        out_indices: &mut [usize],
        out_weights: &mut [f32],
        scratch: &mut RouterScratch,
    ) {
        let num_experts = logits.len();
        let n_group = params.n_group.min(num_experts).max(1);
        let topk_group = params.topk_group.min(n_group).max(1);
        let top_k = params
            .top_k
            .min(num_experts)
            .min(out_indices.len())
            .min(out_weights.len());
        let mut stack = RouterStack::new();
        let RouterStack {
            raw: stack_raw,
            sel: stack_sel,
            ord: stack_ord,
            groups: stack_groups,
        } = &mut stack;
        let RouterScratch {
            raw_scores: heap_raw,
            select_scores: heap_sel,
            expert_order: heap_ord,
            group_scores: heap_group_scores,
            group_order: heap_group_order,
            ..
        } = scratch;
        let Some((raw_scores, select_scores, expert_order)) = Self::router_arrays(
            num_experts,
            (stack_raw, stack_sel, stack_ord),
            (heap_raw, heap_sel, heap_ord),
        ) else {
            return;
        };
        for (i, idx) in expert_order.iter_mut().enumerate() {
            *idx = i;
        }
        for (i, (&logit, (raw, select))) in logits
            .iter()
            .zip(raw_scores.iter_mut().zip(select_scores.iter_mut()))
            .enumerate()
        {
            let score = 1.0 / (1.0 + (-logit).exp());
            *raw = score;
            let b_val = bias.and_then(|b| b.get(i).copied()).unwrap_or(0.0);
            *select = score + b_val;
        }
        let experts_per_group = num_experts.div_euclid(n_group).max(1);
        if topk_group < n_group {
            let Some((group_scores, group_order)) =
                Self::group_arrays(n_group, stack_groups, (heap_group_scores, heap_group_order))
            else {
                return;
            };
            Self::mask_unselected_groups(
                select_scores,
                n_group,
                topk_group,
                experts_per_group,
                group_scores,
                group_order,
            );
        }
        expert_order.sort_by(|&a, &b| {
            let sa = select_scores.get(a).copied().unwrap_or(f32::NEG_INFINITY);
            let sb = select_scores.get(b).copied().unwrap_or(f32::NEG_INFINITY);
            sb.partial_cmp(&sa).unwrap_or(std::cmp::Ordering::Equal)
        });
        let mut sum_w = 0.0f32;
        for (&idx, (dst_idx, dst_w)) in expert_order
            .iter()
            .take(top_k)
            .zip(out_indices.iter_mut().zip(out_weights.iter_mut()))
        {
            let w = if select_scores.get(idx).is_some_and(|s| s.is_finite()) {
                raw_scores.get(idx).copied().unwrap_or(0.0)
            } else {
                0.0
            };
            *dst_idx = idx;
            *dst_w = w;
            sum_w += w;
        }
        let norm_factor = if norm_topk {
            params.routed_scaling / (sum_w + ROUTING_EPS_DENOMINATOR)
        } else {
            params.routed_scaling
        };
        for w in out_weights.iter_mut().take(top_k) {
            *w *= norm_factor;
        }
    }
    fn router_arrays<'a>(
        num_experts: usize,
        stack: (&'a mut [f32], &'a mut [f32], &'a mut [usize]),
        heap: (&'a mut [f32], &'a mut [f32], &'a mut [usize]),
    ) -> Option<(&'a mut [f32], &'a mut [f32], &'a mut [usize])> {
        let scratch_len = heap.0.len();
        let (raw, sel, ord) = if num_experts <= MAX_STACK_EXPERTS {
            stack
        } else {
            heap
        };
        if let (Some(raw), Some(sel), Some(ord)) = (
            raw.get_mut(..num_experts),
            sel.get_mut(..num_experts),
            ord.get_mut(..num_experts),
        ) {
            Some((raw, sel, ord))
        } else {
            tracing::error!(
                num_experts,
                scratch_len,
                "MoeScratch undersized for router scores; routing skipped"
            );
            None
        }
    }
    fn group_arrays<'a>(
        n_group: usize,
        stack: &'a mut GroupStack,
        heap: (&'a mut [f32], &'a mut [usize]),
    ) -> Option<(&'a mut [f32], &'a mut [usize])> {
        let scratch_len = heap.0.len();
        let (scores, order): (&'a mut [f32], &'a mut [usize]) =
            if n_group <= MAX_STACK_ROUTING_GROUPS {
                (&mut stack.scores, &mut stack.order)
            } else {
                heap
            };
        if let (Some(scores), Some(order)) = (scores.get_mut(..n_group), order.get_mut(..n_group)) {
            Some((scores, order))
        } else {
            tracing::error!(
                n_group,
                scratch_len,
                "MoeScratch undersized for routing groups; routing skipped"
            );
            None
        }
    }
    /// Select top-$K$ experts and compute normalized routing weights from logits.
    #[must_use]
    pub fn select_experts(
        logits: &[f32],
        bias: Option<&[f32]>,
        top_k: usize,
        n_group: usize,
        topk_group: usize,
        routed_scaling: f32,
    ) -> (Vec<usize>, Vec<f32>) {
        let num_experts = logits.len();
        let top_k = top_k.min(num_experts);
        let mut chosen_indices = vec![0usize; top_k];
        let mut weights = vec![0.0f32; top_k];
        Self::select_experts_into(
            logits,
            bias,
            top_k,
            n_group,
            topk_group,
            routed_scaling,
            (&mut chosen_indices, &mut weights),
        );
        (chosen_indices, weights)
    }
    /// Select top-$K$ experts under `policy` (`ExactTopK` or `NucleusTopP`).
    #[must_use]
    pub fn select_experts_with_policy(
        logits: &[f32],
        bias: Option<&[f32]>,
        top_k: usize,
        n_group: usize,
        topk_group: usize,
        routed_scaling: f32,
        policy: MoeRoutingPolicy,
    ) -> (Vec<usize>, Vec<f32>) {
        let (mut indices, mut weights) =
            Self::select_experts(logits, bias, top_k, n_group, topk_group, routed_scaling);
        Self::apply_routing_policy_in_place(&mut indices, &mut weights, policy);
        (indices, weights)
    }

    /// Execute the ungated shared expert on input $x$: `shared(x) = down(silu(gate(x)) * up(x))` (Trap T3).
    pub fn forward_shared(&self, x: &[f32], out: &mut [f32]) {
        let inter = self.shared_gate_proj.out_features;
        let (mut gate, mut up, mut intermediate) = (
            vec![0.0f32; inter],
            vec![0.0f32; inter],
            vec![0.0f32; inter],
        );
        self.forward_shared_with_scratch(x, &mut gate, &mut up, &mut intermediate, out);
    }

    /// Execute the ungated shared expert using preallocated scratch buffers.
    pub fn forward_shared_with_scratch(
        &self,
        x: &[f32],
        gate: &mut [f32],
        up: &mut [f32],
        intermediate: &mut [f32],
        out: &mut [f32],
    ) {
        let inter = self.shared_gate_proj.out_features;
        if let (Some(g), Some(u), Some(inter_slice)) = (
            gate.get_mut(..inter),
            up.get_mut(..inter),
            intermediate.get_mut(..inter),
        ) {
            self.shared_gate_proj.forward(x, g);
            if let Some(ref lora) = self.shared_gate_lora {
                lora.apply(x, g);
            }
            self.shared_up_proj.forward(x, u);
            if let Some(ref lora) = self.shared_up_lora {
                lora.apply(x, u);
            }
            if self.swiglu_limit > 0.0 {
                if let Err(err) = clamped_swiglu_cpu(g, u, self.swiglu_limit, inter_slice) {
                    tracing::warn!(
                        "MoeBlock::forward_shared_with_scratch clamped_swiglu_cpu failed: {err}"
                    );
                    return;
                }
            } else {
                swiglu_cpu(g, u, inter_slice);
            }
            self.shared_down_proj.forward(inter_slice, out);
            if let Some(ref lora) = self.shared_down_lora {
                lora.apply(inter_slice, out);
            }
        }
    }

    /// Forward pass executing router -> top-8 -> gathered experts -> combine + UNGATED shared expert (Trap T3).
    ///
    /// # Panics
    /// Panics if `x.len != self.hidden_size` or `out.len != self.hidden_size`.
    pub fn forward(&self, x: &[f32], out: &mut [f32]) {
        self.forward_with_router_logits(x, None, out);
    }

    /// Batched `MoE` forward pass across `num_tokens` tokens.
    ///
    /// # Panics
    /// Panics if `x_batch.len != num_tokens * self.hidden_size` or `out_batch.len != num_tokens * self.hidden_size`.
    pub fn forward_batch(&self, x_batch: &[f32], num_tokens: usize, out_batch: &mut [f32]) {
        forward_batch(self, x_batch, num_tokens, out_batch);
    }

    /// Batched `MoE` forward pass using caller-provided scratch to avoid locking.
    ///
    /// # Panics
    /// Panics if `x_batch.len != num_tokens * self.hidden_size` or `out_batch.len != num_tokens * self.hidden_size`.
    pub fn forward_batch_with_scratch(
        &self,
        x_batch: &[f32],
        num_tokens: usize,
        scratch: &mut MoeScratch,
        out_batch: &mut [f32],
    ) {
        forward_batch_with_scratch(self, x_batch, num_tokens, scratch, out_batch);
    }

    /// Select top-$K$ experts via softmax global top-k into caller-supplied slices using `scratch`.
    pub fn select_experts_softmax_with_scratch(
        logits: &[f32],
        top_k: usize,
        out_indices: &mut [usize],
        out_weights: &mut [f32],
        scratch: &mut RouterScratch,
    ) {
        let top_k = top_k
            .min(logits.len())
            .min(out_indices.len())
            .min(out_weights.len());
        let (Some(out_idx), Some(out_w)) =
            (out_indices.get_mut(..top_k), out_weights.get_mut(..top_k))
        else {
            return;
        };
        let mut stack_u32 = [0u32; MAX_STACK_TOP_K];
        let u32_slice = if top_k <= MAX_STACK_TOP_K {
            stack_u32.get_mut(..top_k)
        } else {
            scratch.indices_u32.get_mut(..top_k)
        };
        let Some(u32_slice) = u32_slice else {
            tracing::error!(
                top_k,
                scratch_len = scratch.indices_u32.len(),
                "RouterScratch undersized for softmax top-k"
            );
            return;
        };
        flm_ops::kernels::moe::router_softmax_topk_cpu(logits, top_k, true, u32_slice, out_w);
        for (dst, &src) in out_idx.iter_mut().zip(u32_slice.iter()) {
            *dst = src as usize;
        }
    }

    /// [`MoeBlock::select_experts_softmax_with_scratch`] with explicit `norm_topk` and `routed_scaling`.
    pub fn select_experts_softmax_with_norm_topk_scratch(
        logits: &[f32],
        top_k: usize,
        norm_topk: bool,
        routed_scaling: f32,
        out_indices: &mut [usize],
        out_weights: &mut [f32],
        scratch: &mut RouterScratch,
    ) {
        let top_k = top_k
            .min(logits.len())
            .min(out_indices.len())
            .min(out_weights.len());
        let (Some(out_idx), Some(out_w)) =
            (out_indices.get_mut(..top_k), out_weights.get_mut(..top_k))
        else {
            return;
        };
        let mut stack_u32 = [0u32; MAX_STACK_TOP_K];
        let u32_slice = if top_k <= MAX_STACK_TOP_K {
            stack_u32.get_mut(..top_k)
        } else {
            scratch.indices_u32.get_mut(..top_k)
        };
        let Some(u32_slice) = u32_slice else {
            tracing::error!(
                top_k,
                scratch_len = scratch.indices_u32.len(),
                "RouterScratch undersized for softmax top-k"
            );
            return;
        };
        flm_ops::kernels::moe::router_softmax_topk_cpu(logits, top_k, norm_topk, u32_slice, out_w);
        if (routed_scaling - 1.0_f32).abs() > f32::EPSILON {
            for w in out_w.iter_mut() {
                *w *= routed_scaling;
            }
        }
        for (dst, &src) in out_idx.iter_mut().zip(u32_slice.iter()) {
            *dst = src as usize;
        }
    }

    /// Select top-$K$ experts via softmax global top-k and return `(indices, weights)`.
    #[must_use]
    pub fn select_experts_softmax(logits: &[f32], top_k: usize) -> (Vec<usize>, Vec<f32>) {
        let top_k = top_k.min(logits.len());
        let mut chosen_indices = vec![0usize; top_k];
        let mut weights = vec![0.0f32; top_k];
        let mut scratch = RouterScratch::for_dims(logits.len(), 1, top_k);
        Self::select_experts_softmax_with_scratch(
            logits,
            top_k,
            &mut chosen_indices,
            &mut weights,
            &mut scratch,
        );
        (chosen_indices, weights)
    }

    pub(super) fn route_topk_into(
        &self,
        logits: &[f32],
        out_idx: &mut [usize],
        out_w: &mut [f32],
        router: &mut RouterScratch,
    ) {
        let top_k = self.top_k.min(out_idx.len()).min(out_w.len());
        let (Some(out_idx), Some(out_w)) = (out_idx.get_mut(..top_k), out_w.get_mut(..top_k))
        else {
            return;
        };
        if self.is_softmax_routing {
            Self::select_experts_softmax_with_norm_topk_scratch(
                logits,
                top_k,
                self.norm_topk,
                self.routed_scaling,
                out_idx,
                out_w,
                router,
            );
        } else {
            let n_group = if self.n_group > 0 {
                self.n_group
            } else {
                ROUTING_NUM_GROUPS
            };
            let topk_group = if self.topk_group > 0 {
                self.topk_group
            } else {
                ROUTING_TOPK_GROUPS
            };
            let params = RouterParams {
                top_k,
                n_group,
                topk_group,
                routed_scaling: self.routed_scaling,
            };
            let bias = (!self.expert_bias.is_empty()).then_some(&self.expert_bias[..]);
            Self::select_experts_with_norm_topk_scratch(
                logits,
                bias,
                params,
                self.norm_topk,
                out_idx,
                out_w,
                router,
            );
        }
    }

    /// Router logits (computed or injected) and the top-k decision, on stack arrays when the
    /// shape allows and on `scratch` otherwise.
    fn compute_logits_and_route<'a>(
        &self,
        x: &[f32],
        router_logits: Option<&'a [f32]>,
        stack: &'a mut RouteStack,
        scratch: &'a mut RoutingScratch,
    ) -> Option<(&'a [usize], &'a [f32])> {
        let logits: &'a [f32] = if let Some(ref_logits) = router_logits {
            ref_logits
        } else {
            let slot = if self.num_experts <= MAX_STACK_EXPERTS {
                stack.logits.get_mut(..self.num_experts)
            } else {
                scratch.logits.get_mut(..self.num_experts)
            };
            let Some(slot) = slot else {
                tracing::error!(
                    num_experts = self.num_experts,
                    "MoeScratch undersized for router logits"
                );
                return None;
            };
            self.compute_router_logits(x, slot);
            slot
        };
        let (idx, w) = if self.top_k <= MAX_STACK_TOP_K {
            (
                stack.idx.get_mut(..self.top_k),
                stack.w.get_mut(..self.top_k),
            )
        } else {
            (
                scratch.indices.get_mut(..self.top_k),
                scratch.weights.get_mut(..self.top_k),
            )
        };
        let (Some(idx), Some(w)) = (idx, w) else {
            tracing::error!(
                top_k = self.top_k,
                "MoeScratch undersized for routing outputs"
            );
            return None;
        };
        self.route_topk_into(logits, idx, w, &mut scratch.router);
        Some((idx, w))
    }

    /// Compute top-k routed expert IDs for input hidden state `x` (`DESIGN.md` §1.6.1).
    #[must_use]
    pub fn route_expert_ids(&self, x: &[f32]) -> Vec<flm_common::ExpertId> {
        let mut stack = RouteStack::new();
        let mut scratch = self.locked_scratch();
        let ids = self
            .compute_logits_and_route(x, None, &mut stack, &mut scratch.routing)
            .map_or_else(Vec::new, |(indices, _)| {
                indices
                    .iter()
                    .copied()
                    .map(flm_common::ExpertId::new)
                    .collect()
            });
        drop(scratch);
        ids
    }

    /// Compute top-k routed expert indices for input hidden state `x` into `out_indices` without heap allocation.
    pub fn route_expert_indices_into(&self, x: &[f32], out_indices: &mut Vec<usize>) {
        out_indices.clear();
        let mut stack = RouteStack::new();
        let mut scratch = self.locked_scratch();
        if let Some((indices, _)) =
            self.compute_logits_and_route(x, None, &mut stack, &mut scratch.routing)
        {
            out_indices.extend_from_slice(indices);
        }
        drop(scratch);
    }

    /// Forward pass executing router (or using injected `router_logits`) -> top-8 -> gathered
    /// experts -> combine + UNGATED shared expert (Trap T3).
    ///
    /// # Panics
    /// Panics if `x.len != self.hidden_size` or `out.len != self.hidden_size`.
    pub fn forward_with_router_logits(
        &self,
        x: &[f32],
        router_logits: Option<&[f32]>,
        out: &mut [f32],
    ) {
        let mut scratch = self.locked_scratch();
        self.forward_with_scratch(x, router_logits, &mut scratch, out);
    }

    /// [`MoeBlock::forward_with_router_logits`] with a caller-owned [`MoeScratch`] (`MoeBlock::new_scratch`).
    ///
    /// # Panics
    /// Panics if `x.len != self.hidden_size` or `out.len != self.hidden_size`.
    pub fn forward_with_scratch(
        &self,
        x: &[f32],
        router_logits: Option<&[f32]>,
        scratch: &mut MoeScratch,
        out: &mut [f32],
    ) {
        assert_eq!(x.len(), self.hidden_size);
        assert_eq!(out.len(), self.hidden_size);

        let mut route_stack = RouteStack::new();
        let Some((indices, weights)) =
            self.compute_logits_and_route(x, router_logits, &mut route_stack, &mut scratch.routing)
        else {
            return;
        };
        let mut expert_stack = ExpertStack::new();
        let Some((gate_scratch, up_scratch, inter_scratch, expert_out)) =
            self.expert_buffers(&mut expert_stack, &mut scratch.expert)
        else {
            return;
        };

        out.fill(0.0);
        if self.hidden_size >= MIN_PARALLEL_EXPERT_HIDDEN_SIZE
            && self.paged_lora_bank.is_none()
            && indices.len() > 1
            && self.moe_intermediate_size <= MAX_STACK_INTERMEDIATE
        {
            scratch::ensure_worker_expert_scratch_warmed(self, 1);
            let total_out = indices.len().saturating_mul(self.hidden_size);
            SINGLE_TOKEN_TOPK_OUT.with(|cell| {
                let mut topk_out = cell.borrow_mut();
                if topk_out.len() < total_out {
                    topk_out.resize(total_out, 0.0);
                }
                if let Some(active_out) = topk_out.get_mut(..total_out) {
                    flm_common::parallel_scoped::scoped_chunks_mut(
                        active_out,
                        self.hidden_size,
                        |slot_idx, slot_out| {
                            if let Some(&idx) = indices.get(slot_idx)
                                && let Some(expert) = self.experts.get(idx)
                            {
                                let mut worker_stack = ExpertStack::new();
                                expert.forward_with_scratch_variant(
                                    x,
                                    self.effective_swiglu_variant(),
                                    &mut worker_stack.gate,
                                    &mut worker_stack.up,
                                    &mut worker_stack.inter,
                                    slot_out,
                                );
                            } else {
                                slot_out.fill(0.0);
                            }
                        },
                    );
                    for (slot_out, &w) in active_out
                        .chunks_exact(self.hidden_size)
                        .zip(weights.iter())
                    {
                        for (o, &eo) in out.iter_mut().zip(slot_out.iter()) {
                            *o += w * eo;
                        }
                    }
                }
            });
        } else {
            for (&idx, &w) in indices.iter().zip(weights.iter()) {
                if let Some(expert) = self.experts.get(idx) {
                    expert.forward_with_scratch_variant(
                        x,
                        self.effective_swiglu_variant(),
                        gate_scratch,
                        up_scratch,
                        inter_scratch,
                        expert_out,
                    );
                    if let Some(ref bank) = self.paged_lora_bank
                        && let Some(adapter) = bank.expert_adapters.get(idx)
                    {
                        adapter.apply(x, expert_out);
                    }
                    for (o, &eo) in out.iter_mut().zip(expert_out.iter()) {
                        *o += w * eo;
                    }
                }
            }
        }

        if self.shared_gate_proj.out_features > 0 {
            self.forward_shared_with_scratch(
                x,
                gate_scratch,
                up_scratch,
                inter_scratch,
                expert_out,
            );
            let scale = self.shared_expert_gate.as_ref().map_or(1.0, |s_gate| {
                let dot = flm_simd::dot_f32(x, s_gate);
                1.0 / (1.0 + (-dot).exp())
            });
            for (o, &so) in out.iter_mut().zip(expert_out.iter()) {
                *o += scale * so;
            }
        }
    }
}
