//! Execution graph, explicit compute barrier placement, and hazard audit.
//!
//! Conforms to `docs/design/numerics_and_quant.md` §6.7.3–§6.7.4:
//! - Exact per-token dispatch sequence across all 24 decoder layers.
//! - Explicit compute barriers placed between dependent compute dispatches.
//! - Mechanical verification of the barrier invariant:
//!   "Every arena sub-region written by dispatch $N$ and read by dispatch $N+k$ has a
//!   compute barrier somewhere in $(N, N+k)$. The residual double-buffer is the one
//!   deliberate exemption: `h_a` and `h_b` are never read-then-written within the same layer."

use flm_common::LayerPlan;
use gpu_compute::{
    error::DeviceError,
    recorder::{CommandRecorder, Stage},
};

use crate::arena::ArenaRegion;

// Named string constants to eliminate bare string literals in library code (AGENTS.md §4).
const CITATION_DESIGN_673_674: &str = "docs/design/numerics_and_quant.md §6.7.3, §6.7.4";

const DISPATCH_EMBED_LOOKUP: &str = "embed_lookup_4bit";
const DISPATCH_RMSNORM_PRE: &str = "rmsnorm_qmv (pre-attention)";
const DISPATCH_ATTENTION: &str = "attention (mla / kda)";
const DISPATCH_RESIDUAL_ADD_ATTN: &str = "add (h_b = h_a + h_attn)";
const DISPATCH_RMSNORM_POST: &str = "rmsnorm_qmv (post-attention / mlp input)";
const DISPATCH_DENSE_MLP: &str = "swiglu_down_proj (layer 0 dense mlp)";
const DISPATCH_MOE_ROUTER: &str = "moe fused_router (layers 1..23)";
const DISPATCH_MOE_GATHER: &str = "gather_qmv_4bit (layers 1..23)";
const DISPATCH_MOE_SWIGLU: &str = "swiglu_down_proj (layers 1..23 expert down)";
const DISPATCH_MOE_COMBINE: &str = "moe_combine (layers 1..23)";
const DISPATCH_RESIDUAL_ADD_MLP: &str = "add (h_a = h_b + h_mlp)";
const DISPATCH_CLIP_GUARD: &str = "clip_nan_guard (Trap T1)";
const DISPATCH_FINAL_NORM: &str = "rmsnorm (final)";
const DISPATCH_LM_HEAD: &str = "qmv_4bit (lm_head, Trap T11)";
const DISPATCH_SAMPLE_ARGMAX: &str = "sample / argmax";

const HAZARD_DESC_EMBED_TO_PRENORM: &str =
    "RAW on h_a: pre-attention norm reads token embedding outputs";
const HAZARD_DESC_PRENORM_TO_ATTN: &str =
    "RAW on h_norm: attention reads pre-attention normalized activations";
const HAZARD_DESC_ATTN_TO_ADD: &str =
    "RAW on h_attn: residual addition accumulates attention projection outputs";
const HAZARD_DESC_ADD_TO_POSTNORM: &str =
    "RAW on h_b: post-attention norm reads attention residual sum";
const HAZARD_DESC_POSTNORM_TO_DENSE: &str =
    "RAW on m_in: layer-0 dense SwiGLU reads post-attention normalized activations";
const HAZARD_DESC_POSTNORM_TO_ROUTER: &str =
    "RAW on m_in: MoE fused router reads post-attention normalized activations";
const HAZARD_DESC_MOE_GATHER_TO_SWIGLU: &str =
    "RAW on expert_scratch (gate/up): expert SwiGLU reads gathered GEMV projections";
const HAZARD_DESC_MOE_SWIGLU_TO_COMBINE: &str =
    "RAW on expert_scratch (down): moe_combine accumulates down-projected expert outputs";
const HAZARD_DESC_MLP_TO_ADD: &str =
    "RAW on h_mlp: second residual addition accumulates MLP / MoE combine outputs";
const HAZARD_DESC_ADD_TO_CLIP: &str =
    "RAW on h_a: Trap T1 NaN/clip guard sanitizes second residual addition outputs";
const HAZARD_DESC_CLIP_TO_NEXT_PRENORM: &str =
    "RAW on h_a: next layer pre-attention norm reads sanitized hidden activations";
const HAZARD_DESC_CLIP_TO_FINAL_NORM: &str =
    "RAW on h_a: final RMSNorm reads sanitized hidden activations from final layer";
const HAZARD_DESC_FINAL_NORM_TO_LM_HEAD: &str =
    "RAW on h_norm: lm_head projection reads final normalized hidden state";
const HAZARD_DESC_LM_HEAD_TO_SAMPLE: &str =
    "RAW on logits: token sampler reads vocabulary logits produced by lm_head";

const ERR_HAZARD_VIOLATION: &str =
    "Detected unhandled Read-After-Write hazard in dispatch sequence";

/// Explicit compute barrier site guarding a specific read-after-write (RAW) hazard.
///
/// Every variant corresponds to an explicit barrier `B` documented in `docs/design/numerics_and_quant.md` §6.7.3.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ComputeBarrier {
    /// Guards RAW hazard on `h_a` between `embed_lookup_4bit` and layer-0 `rmsnorm_qmv`.
    ///
    /// - **Source Dispatch:** `embed_lookup_4bit` (writes `h_a`).
    /// - **Destination Dispatch:** `rmsnorm_qmv` (reads `h_a`).
    /// - **Arena Region:** [`ArenaRegion::ResidualA`].
    /// - **Design Citation:** `docs/design/numerics_and_quant.md` §6.7.3, §6.7.4.
    EmbedToPreNorm,

    /// Guards RAW hazard on `h_norm` between pre-attention `rmsnorm_qmv` and `attention`.
    ///
    /// - **Source Dispatch:** `rmsnorm_qmv` (writes `h_norm`).
    /// - **Destination Dispatch:** `attention` (MLA / KDA, reads `h_norm`).
    /// - **Arena Region:** [`ArenaRegion::NormHidden`].
    /// - **Design Citation:** `docs/design/numerics_and_quant.md` §6.7.3, §6.7.4.
    PreNormToAttention,

    /// Guards RAW hazard on `h_attn` between `attention` and attention residual `add`.
    ///
    /// - **Source Dispatch:** `attention` (MLA / KDA, writes `h_attn`).
    /// - **Destination Dispatch:** `add` (`h_b = h_a + h_attn`, reads `h_attn` and `h_a`).
    /// - **Arena Region:** [`ArenaRegion::AttentionOut`].
    /// - **Design Citation:** `docs/design/numerics_and_quant.md` §6.7.3, §6.7.4.
    AttentionToResidualAdd,

    /// Guards RAW hazard on `h_b` between attention residual `add` and post-attention `rmsnorm_qmv`.
    ///
    /// - **Source Dispatch:** `add` (`h_b = h_a + h_attn`, writes `h_b`).
    /// - **Destination Dispatch:** `rmsnorm_qmv` (post-attention, reads `h_b`).
    /// - **Arena Region:** [`ArenaRegion::ResidualB`].
    /// - **Design Citation:** `docs/design/numerics_and_quant.md` §6.7.3, §6.7.4.
    ResidualAddToPostNorm,

    /// Guards RAW hazard on `m_in` between post-attention `rmsnorm_qmv` and dense `swiglu_down_proj` in layer 0.
    ///
    /// - **Source Dispatch:** `rmsnorm_qmv` (writes `m_in`).
    /// - **Destination Dispatch:** `swiglu_down_proj` (layer 0 dense MLP, reads `m_in`).
    /// - **Arena Region:** [`ArenaRegion::MlpInput`].
    /// - **Design Citation:** `docs/design/numerics_and_quant.md` §6.7.3, §6.7.4.
    PostNormToDenseMlp,

    /// Guards RAW hazard on `m_in` between post-attention `rmsnorm_qmv` and `MoE` `fused_router` in layers 1..23.
    ///
    /// - **Source Dispatch:** `rmsnorm_qmv` (writes `m_in`).
    /// - **Destination Dispatch:** `moe fused_router` (reads `m_in`).
    /// - **Arena Region:** [`ArenaRegion::MlpInput`].
    /// - **Design Citation:** `docs/design/numerics_and_quant.md` §6.7.3, §6.7.4.
    PostNormToRouter,

    /// Guards RAW hazard on `expert_scratch` (gate/up projections) between `gather_qmv_4bit` and `swiglu_down_proj`.
    ///
    /// - **Source Dispatch:** `gather_qmv_4bit` (writes expert gate/up in `expert_scratch`).
    /// - **Destination Dispatch:** `swiglu_down_proj` (reads gate/up, writes expert down outputs).
    /// - **Arena Region:** [`ArenaRegion::ExpertScratch`].
    /// - **Design Citation:** `docs/design/numerics_and_quant.md` §6.7.3, §6.7.4.
    MoEGateUpToSwiGlu,

    /// Guards RAW hazard on `expert_scratch` (down outputs) between `swiglu_down_proj` and `moe_combine`.
    ///
    /// - **Source Dispatch:** `swiglu_down_proj` (writes expert down outputs in `expert_scratch`).
    /// - **Destination Dispatch:** `moe_combine` (reads expert down outputs and routing weights).
    /// - **Arena Region:** [`ArenaRegion::ExpertScratch`].
    /// - **Design Citation:** `docs/design/numerics_and_quant.md` §6.7.3, §6.7.4.
    MoESwiGluToCombine,

    /// Guards RAW hazard on `h_mlp` between MLP / `MoE` combine and second residual addition.
    ///
    /// - **Source Dispatch:** `swiglu_down_proj` (layer 0) or `moe_combine` (layers 1..23, writes `h_mlp`).
    /// - **Destination Dispatch:** `add` (`h_a = h_b + h_mlp`, reads `h_mlp` and `h_b`).
    /// - **Arena Region:** [`ArenaRegion::MlpOut`].
    /// - **Design Citation:** `docs/design/numerics_and_quant.md` §6.7.3, §6.7.4.
    MlpToResidualAdd,

    /// Guards RAW hazard on `h_a` between second residual `add` and Trap T1 NaN/clip guard.
    ///
    /// - **Source Dispatch:** `add` (`h_a = h_b + h_mlp`, writes `h_a`).
    /// - **Destination Dispatch:** `clip_nan_guard` (reads and writes `h_a` in-place).
    /// - **Arena Region:** [`ArenaRegion::ResidualA`].
    /// - **Design Citation:** `docs/design/numerics_and_quant.md` §6.7.3, §6.7.4.
    ResidualAddToClipGuard,

    /// Guards RAW hazard on `h_a` between Trap T1 NaN/clip guard of layer $L$ and pre-attention norm of layer $L+1$.
    ///
    /// - **Source Dispatch:** `clip_nan_guard` of layer $L$ (writes `h_a`).
    /// - **Destination Dispatch:** `rmsnorm_qmv` of layer $L+1$ (reads `h_a`).
    /// - **Arena Region:** [`ArenaRegion::ResidualA`].
    /// - **Design Citation:** `docs/design/numerics_and_quant.md` §6.7.3, §6.7.4.
    ClipGuardToNextLayerPreNorm,

    /// Guards RAW hazard on `h_a` between Trap T1 NaN/clip guard of layer 23 and final `rmsnorm`.
    ///
    /// - **Source Dispatch:** `clip_nan_guard` of layer 23 (writes `h_a`).
    /// - **Destination Dispatch:** `rmsnorm` (final layer norm, reads `h_a`).
    /// - **Arena Region:** [`ArenaRegion::ResidualA`].
    /// - **Design Citation:** `docs/design/numerics_and_quant.md` §6.7.3, §6.7.4.
    ClipGuardToFinalNorm,

    /// Guards RAW hazard on `h_norm` between final `rmsnorm` and `lm_head` projection (`qmv_4bit`).
    ///
    /// - **Source Dispatch:** `rmsnorm` (final, writes `h_norm`).
    /// - **Destination Dispatch:** `qmv_4bit` (`lm_head`, last token position only, Trap T11).
    /// - **Arena Region:** [`ArenaRegion::NormHidden`].
    /// - **Design Citation:** `docs/design/numerics_and_quant.md` §6.7.3, §6.7.4.
    FinalNormToLmHead,

    /// Guards RAW hazard on `logits` between `lm_head` projection and sampling / host transfer.
    ///
    /// - **Source Dispatch:** `qmv_4bit` (`lm_head`, writes `logits`).
    /// - **Destination Dispatch:** `sample / argmax` or staging copy (reads `logits`).
    /// - **Arena Region:** [`ArenaRegion::Logits`].
    /// - **Design Citation:** `docs/design/numerics_and_quant.md` §6.7.3, §6.7.4.
    LmHeadToSampleOrReadback,
}

const DEFAULT_HAZARD_GUARD: HazardGuard = HazardGuard {
    barrier: ComputeBarrier::EmbedToPreNorm,
    source_dispatch: DISPATCH_EMBED_LOOKUP,
    destination_dispatch: DISPATCH_RMSNORM_PRE,
    guarded_region: ArenaRegion::ResidualA,
    hazard_description: HAZARD_DESC_EMBED_TO_PRENORM,
    design_citation: CITATION_DESIGN_673_674,
};

impl ComputeBarrier {
    /// Zero-based numerical index of the barrier variant (0..14).
    #[must_use]
    pub const fn index(self) -> usize {
        match self {
            Self::EmbedToPreNorm => 0,
            Self::PreNormToAttention => 1,
            Self::AttentionToResidualAdd => 2,
            Self::ResidualAddToPostNorm => 3,
            Self::PostNormToDenseMlp => 4,
            Self::PostNormToRouter => 5,
            Self::MoEGateUpToSwiGlu => 6,
            Self::MoESwiGluToCombine => 7,
            Self::MlpToResidualAdd => 8,
            Self::ResidualAddToClipGuard => 9,
            Self::ClipGuardToNextLayerPreNorm => 10,
            Self::ClipGuardToFinalNorm => 11,
            Self::FinalNormToLmHead => 12,
            Self::LmHeadToSampleOrReadback => 13,
        }
    }

    /// Returns full hazard audit metadata for this barrier.
    #[must_use]
    pub fn hazard_guard(self) -> HazardGuard {
        HAZARD_GUARDS
            .get(self.index())
            .copied()
            .unwrap_or(DEFAULT_HAZARD_GUARD)
    }

    /// Records this compute barrier into a [`CommandRecorder`].
    ///
    /// # Errors
    /// Returns [`DeviceError::Backend`] if recording the pipeline barrier fails.
    pub fn record(self, recorder: &mut dyn CommandRecorder) -> Result<(), DeviceError> {
        recorder.barrier(Stage::Compute, Stage::Compute)
    }
}

/// Metadata documenting the exact Read-After-Write hazard guarded by a compute barrier.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HazardGuard {
    /// The compute barrier site.
    pub barrier: ComputeBarrier,
    /// The source compute dispatch producing data into the arena sub-region.
    pub source_dispatch: &'static str,
    /// The destination compute dispatch consuming data from the arena sub-region.
    pub destination_dispatch: &'static str,
    /// The arena sub-region containing the hazard.
    pub guarded_region: ArenaRegion,
    /// Human-readable explanation of the hazard.
    pub hazard_description: &'static str,
    /// Citation in DESIGN.md specifying this barrier.
    pub design_citation: &'static str,
}

/// Static lookup table of all 14 hazard guards corresponding to [`ComputeBarrier`].
const HAZARD_GUARDS: [HazardGuard; 14] = [
    HazardGuard {
        barrier: ComputeBarrier::EmbedToPreNorm,
        source_dispatch: DISPATCH_EMBED_LOOKUP,
        destination_dispatch: DISPATCH_RMSNORM_PRE,
        guarded_region: ArenaRegion::ResidualA,
        hazard_description: HAZARD_DESC_EMBED_TO_PRENORM,
        design_citation: CITATION_DESIGN_673_674,
    },
    HazardGuard {
        barrier: ComputeBarrier::PreNormToAttention,
        source_dispatch: DISPATCH_RMSNORM_PRE,
        destination_dispatch: DISPATCH_ATTENTION,
        guarded_region: ArenaRegion::NormHidden,
        hazard_description: HAZARD_DESC_PRENORM_TO_ATTN,
        design_citation: CITATION_DESIGN_673_674,
    },
    HazardGuard {
        barrier: ComputeBarrier::AttentionToResidualAdd,
        source_dispatch: DISPATCH_ATTENTION,
        destination_dispatch: DISPATCH_RESIDUAL_ADD_ATTN,
        guarded_region: ArenaRegion::AttentionOut,
        hazard_description: HAZARD_DESC_ATTN_TO_ADD,
        design_citation: CITATION_DESIGN_673_674,
    },
    HazardGuard {
        barrier: ComputeBarrier::ResidualAddToPostNorm,
        source_dispatch: DISPATCH_RESIDUAL_ADD_ATTN,
        destination_dispatch: DISPATCH_RMSNORM_POST,
        guarded_region: ArenaRegion::ResidualB,
        hazard_description: HAZARD_DESC_ADD_TO_POSTNORM,
        design_citation: CITATION_DESIGN_673_674,
    },
    HazardGuard {
        barrier: ComputeBarrier::PostNormToDenseMlp,
        source_dispatch: DISPATCH_RMSNORM_POST,
        destination_dispatch: DISPATCH_DENSE_MLP,
        guarded_region: ArenaRegion::MlpInput,
        hazard_description: HAZARD_DESC_POSTNORM_TO_DENSE,
        design_citation: CITATION_DESIGN_673_674,
    },
    HazardGuard {
        barrier: ComputeBarrier::PostNormToRouter,
        source_dispatch: DISPATCH_RMSNORM_POST,
        destination_dispatch: DISPATCH_MOE_ROUTER,
        guarded_region: ArenaRegion::MlpInput,
        hazard_description: HAZARD_DESC_POSTNORM_TO_ROUTER,
        design_citation: CITATION_DESIGN_673_674,
    },
    HazardGuard {
        barrier: ComputeBarrier::MoEGateUpToSwiGlu,
        source_dispatch: DISPATCH_MOE_GATHER,
        destination_dispatch: DISPATCH_MOE_SWIGLU,
        guarded_region: ArenaRegion::ExpertScratch,
        hazard_description: HAZARD_DESC_MOE_GATHER_TO_SWIGLU,
        design_citation: CITATION_DESIGN_673_674,
    },
    HazardGuard {
        barrier: ComputeBarrier::MoESwiGluToCombine,
        source_dispatch: DISPATCH_MOE_SWIGLU,
        destination_dispatch: DISPATCH_MOE_COMBINE,
        guarded_region: ArenaRegion::ExpertScratch,
        hazard_description: HAZARD_DESC_MOE_SWIGLU_TO_COMBINE,
        design_citation: CITATION_DESIGN_673_674,
    },
    HazardGuard {
        barrier: ComputeBarrier::MlpToResidualAdd,
        source_dispatch: DISPATCH_MOE_COMBINE,
        destination_dispatch: DISPATCH_RESIDUAL_ADD_MLP,
        guarded_region: ArenaRegion::MlpOut,
        hazard_description: HAZARD_DESC_MLP_TO_ADD,
        design_citation: CITATION_DESIGN_673_674,
    },
    HazardGuard {
        barrier: ComputeBarrier::ResidualAddToClipGuard,
        source_dispatch: DISPATCH_RESIDUAL_ADD_MLP,
        destination_dispatch: DISPATCH_CLIP_GUARD,
        guarded_region: ArenaRegion::ResidualA,
        hazard_description: HAZARD_DESC_ADD_TO_CLIP,
        design_citation: CITATION_DESIGN_673_674,
    },
    HazardGuard {
        barrier: ComputeBarrier::ClipGuardToNextLayerPreNorm,
        source_dispatch: DISPATCH_CLIP_GUARD,
        destination_dispatch: DISPATCH_RMSNORM_PRE,
        guarded_region: ArenaRegion::ResidualA,
        hazard_description: HAZARD_DESC_CLIP_TO_NEXT_PRENORM,
        design_citation: CITATION_DESIGN_673_674,
    },
    HazardGuard {
        barrier: ComputeBarrier::ClipGuardToFinalNorm,
        source_dispatch: DISPATCH_CLIP_GUARD,
        destination_dispatch: DISPATCH_FINAL_NORM,
        guarded_region: ArenaRegion::ResidualA,
        hazard_description: HAZARD_DESC_CLIP_TO_FINAL_NORM,
        design_citation: CITATION_DESIGN_673_674,
    },
    HazardGuard {
        barrier: ComputeBarrier::FinalNormToLmHead,
        source_dispatch: DISPATCH_FINAL_NORM,
        destination_dispatch: DISPATCH_LM_HEAD,
        guarded_region: ArenaRegion::NormHidden,
        hazard_description: HAZARD_DESC_FINAL_NORM_TO_LM_HEAD,
        design_citation: CITATION_DESIGN_673_674,
    },
    HazardGuard {
        barrier: ComputeBarrier::LmHeadToSampleOrReadback,
        source_dispatch: DISPATCH_LM_HEAD,
        destination_dispatch: DISPATCH_SAMPLE_ARGMAX,
        guarded_region: ArenaRegion::Logits,
        hazard_description: HAZARD_DESC_LM_HEAD_TO_SAMPLE,
        design_citation: CITATION_DESIGN_673_674,
    },
];

/// A discrete dispatch operation in the per-token forward execution graph.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DispatchStep {
    /// Token embedding dequantization lookup.
    EmbedLookup,
    /// Pre-attention `RMSNorm` (`h_norm = rmsnorm(h_a)`).
    PreAttentionNorm {
        /// Layer index (0..24).
        layer: usize,
    },
    /// Attention projection kernel (MLA or KDA).
    Attention {
        /// Layer index (0..24).
        layer: usize,
    },
    /// Attention residual add (`h_b = h_a + h_attn`).
    AttentionResidualAdd {
        /// Layer index (0..24).
        layer: usize,
    },
    /// Post-attention `RMSNorm` (`m_in = rmsnorm(h_b)`).
    PostAttentionNorm {
        /// Layer index (0..24).
        layer: usize,
    },
    /// Layer 0 Dense `SwiGLU` MLP.
    DenseMlp,
    /// `MoE` fused sigmoid group top-k router.
    MoeRouter {
        /// Layer index (1..24).
        layer: usize,
    },
    /// `MoE` expert 4-bit gather GEMV.
    MoeGatherQmv {
        /// Layer index (1..24).
        layer: usize,
    },
    /// `MoE` expert `SwiGLU` down-projection.
    MoeSwiGlu {
        /// Layer index (1..24).
        layer: usize,
    },
    /// `MoE` combine and weighted accumulation.
    MoeCombine {
        /// Layer index (1..24).
        layer: usize,
    },
    /// MLP residual add (`h_a = h_b + h_mlp`).
    MlpResidualAdd {
        /// Layer index (0..24).
        layer: usize,
    },
    /// Trap T1 NaN and hidden-state clipping guard.
    ClipGuard {
        /// Layer index (0..24).
        layer: usize,
    },
    /// Final `RMSNorm` before vocabulary projection.
    FinalNorm,
    /// Language model projection head (last token position only, Trap T11).
    LmHead,
    /// Greedy argmax or stochastic sampling.
    SampleArgmax,
}

impl DispatchStep {
    /// Returns the arena sub-regions read by this dispatch.
    #[must_use]
    pub const fn reads(self) -> &'static [ArenaRegion] {
        match self {
            Self::EmbedLookup => &[],
            Self::PreAttentionNorm { .. } | Self::ClipGuard { .. } | Self::FinalNorm => {
                &[ArenaRegion::ResidualA]
            }
            Self::Attention { .. } | Self::LmHead => &[ArenaRegion::NormHidden],
            Self::AttentionResidualAdd { .. } => {
                &[ArenaRegion::ResidualA, ArenaRegion::AttentionOut]
            }
            Self::PostAttentionNorm { .. } => &[ArenaRegion::ResidualB],
            Self::DenseMlp | Self::MoeRouter { .. } => &[ArenaRegion::MlpInput],
            Self::MoeGatherQmv { .. } => &[ArenaRegion::MlpInput, ArenaRegion::TopKIndices],
            Self::MoeSwiGlu { .. } => &[ArenaRegion::ExpertScratch],
            Self::MoeCombine { .. } => &[ArenaRegion::ExpertScratch, ArenaRegion::TopKWeights],
            Self::MlpResidualAdd { .. } => &[ArenaRegion::ResidualB, ArenaRegion::MlpOut],
            Self::SampleArgmax => &[ArenaRegion::Logits],
        }
    }

    /// Returns the arena sub-regions written by this dispatch.
    #[must_use]
    pub const fn writes(self) -> &'static [ArenaRegion] {
        match self {
            Self::EmbedLookup | Self::MlpResidualAdd { .. } | Self::ClipGuard { .. } => {
                &[ArenaRegion::ResidualA]
            }
            Self::PreAttentionNorm { .. } | Self::FinalNorm => &[ArenaRegion::NormHidden],
            Self::Attention { .. } => &[ArenaRegion::AttentionOut],
            Self::AttentionResidualAdd { .. } => &[ArenaRegion::ResidualB],
            Self::PostAttentionNorm { .. } => &[ArenaRegion::MlpInput],
            Self::DenseMlp | Self::MoeCombine { .. } => &[ArenaRegion::MlpOut],
            Self::MoeRouter { .. } => &[
                ArenaRegion::RouterLogits,
                ArenaRegion::TopKIndices,
                ArenaRegion::TopKWeights,
            ],
            Self::MoeGatherQmv { .. } | Self::MoeSwiGlu { .. } => &[ArenaRegion::ExpertScratch],
            Self::LmHead => &[ArenaRegion::Logits],
            Self::SampleArgmax => &[],
        }
    }
}

/// An entry in the per-token dispatch and synchronization graph.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GraphNode {
    /// A compute dispatch executing on the GPU.
    Dispatch(DispatchStep),
    /// An explicit compute-to-compute memory barrier.
    Barrier(ComputeBarrier),
    /// Host synchronization point after router (`docs/design/numerics_and_quant.md` §6.7.3 / §6.7.7).
    HostSync {
        /// Layer index (1..24).
        layer: usize,
    },
}

/// Complete barrier and dispatch execution plan for the full model forward pass.
#[derive(Debug, Clone)]
pub struct BarrierPlan {
    nodes: Vec<GraphNode>,
}

impl BarrierPlan {
    /// Generates the canonical execution plan for a set of layer plans (`docs/design/numerics_and_quant.md` §6.7.3).
    #[must_use]
    pub fn build(plans: &[LayerPlan]) -> Self {
        let mut nodes = Vec::with_capacity(plans.len() * 12 + 8);

        // 1. Token embedding lookup
        nodes.push(GraphNode::Dispatch(DispatchStep::EmbedLookup));
        nodes.push(GraphNode::Barrier(ComputeBarrier::EmbedToPreNorm));

        let num_layers = plans.len();
        for (layer_idx, plan) in plans.iter().enumerate() {
            let is_dense = layer_idx == 0 || plan.mlp == flm_common::MlpKind::Dense;

            // Pre-attention norm
            nodes.push(GraphNode::Dispatch(DispatchStep::PreAttentionNorm {
                layer: layer_idx,
            }));
            nodes.push(GraphNode::Barrier(ComputeBarrier::PreNormToAttention));

            // Attention mechanism
            nodes.push(GraphNode::Dispatch(DispatchStep::Attention {
                layer: layer_idx,
            }));
            nodes.push(GraphNode::Barrier(ComputeBarrier::AttentionToResidualAdd));

            // Attention residual add: h_b = h_a + h_attn
            nodes.push(GraphNode::Dispatch(DispatchStep::AttentionResidualAdd {
                layer: layer_idx,
            }));
            nodes.push(GraphNode::Barrier(ComputeBarrier::ResidualAddToPostNorm));

            // Post-attention norm: m_in = post_attention_norm(h_b)
            nodes.push(GraphNode::Dispatch(DispatchStep::PostAttentionNorm {
                layer: layer_idx,
            }));

            if is_dense {
                nodes.push(GraphNode::Barrier(ComputeBarrier::PostNormToDenseMlp));
                nodes.push(GraphNode::Dispatch(DispatchStep::DenseMlp));
            } else {
                nodes.push(GraphNode::Barrier(ComputeBarrier::PostNormToRouter));
                nodes.push(GraphNode::Dispatch(DispatchStep::MoeRouter {
                    layer: layer_idx,
                }));

                // Host sync point after router (docs/design/numerics_and_quant.md §6.7.3 & §6.7.7)
                nodes.push(GraphNode::HostSync { layer: layer_idx });

                nodes.push(GraphNode::Dispatch(DispatchStep::MoeGatherQmv {
                    layer: layer_idx,
                }));
                nodes.push(GraphNode::Barrier(ComputeBarrier::MoEGateUpToSwiGlu));

                nodes.push(GraphNode::Dispatch(DispatchStep::MoeSwiGlu {
                    layer: layer_idx,
                }));
                nodes.push(GraphNode::Barrier(ComputeBarrier::MoESwiGluToCombine));

                nodes.push(GraphNode::Dispatch(DispatchStep::MoeCombine {
                    layer: layer_idx,
                }));
            }

            // MLP residual add: h_a = h_b + h_mlp
            nodes.push(GraphNode::Barrier(ComputeBarrier::MlpToResidualAdd));
            nodes.push(GraphNode::Dispatch(DispatchStep::MlpResidualAdd {
                layer: layer_idx,
            }));

            // Trap T1: NaN and hidden clipping guard
            nodes.push(GraphNode::Barrier(ComputeBarrier::ResidualAddToClipGuard));
            nodes.push(GraphNode::Dispatch(DispatchStep::ClipGuard {
                layer: layer_idx,
            }));

            // Barrier after clip guard to guard next layer's pre-norm or final norm
            if layer_idx + 1 < num_layers {
                nodes.push(GraphNode::Barrier(
                    ComputeBarrier::ClipGuardToNextLayerPreNorm,
                ));
            } else {
                nodes.push(GraphNode::Barrier(ComputeBarrier::ClipGuardToFinalNorm));
            }
        }

        // Final RMSNorm
        nodes.push(GraphNode::Dispatch(DispatchStep::FinalNorm));
        nodes.push(GraphNode::Barrier(ComputeBarrier::FinalNormToLmHead));

        // Language model projection head (last position only, Trap T11)
        nodes.push(GraphNode::Dispatch(DispatchStep::LmHead));
        nodes.push(GraphNode::Barrier(ComputeBarrier::LmHeadToSampleOrReadback));

        // Final sample / argmax
        nodes.push(GraphNode::Dispatch(DispatchStep::SampleArgmax));

        Self { nodes }
    }

    /// Construct a barrier plan from a custom sequence of graph nodes.
    #[must_use]
    pub const fn from_nodes(nodes: Vec<GraphNode>) -> Self {
        Self { nodes }
    }

    /// Access the ordered slice of execution graph nodes.
    #[must_use]
    pub fn nodes(&self) -> &[GraphNode] {
        &self.nodes
    }

    /// Count the total number of compute barriers placed in the plan.
    #[must_use]
    pub fn barrier_count(&self) -> usize {
        self.nodes
            .iter()
            .filter(|n| matches!(n, GraphNode::Barrier(_)))
            .count()
    }

    /// Count the total number of dispatches recorded in the plan.
    #[must_use]
    pub fn dispatch_count(&self) -> usize {
        self.nodes
            .iter()
            .filter(|n| matches!(n, GraphNode::Dispatch(_)))
            .count()
    }

    /// Mechanically verifies the barrier rule invariant from `docs/design/numerics_and_quant.md` §6.7.4:
    ///
    /// "Every arena sub-region written by dispatch $N$ and read by dispatch $N+k$ has a compute barrier
    ///  somewhere in $(N, N+k)$. The residual double-buffer is the one deliberate exemption:
    ///  `h_a` and `h_b` are never read-then-written within the same layer."
    ///
    /// # Errors
    /// Returns an error description citing the violating hazard if an unbuffered RAW hazard exists.
    pub fn validate_barrier_invariant(&self) -> Result<(), &'static str> {
        let mut dirty = [false; 11];

        for node in &self.nodes {
            match *node {
                GraphNode::Dispatch(dispatch) => {
                    // Check all reads against dirty tracking
                    for &read_reg in dispatch.reads() {
                        let reg_idx = read_reg.index();
                        if matches!(dirty.get(reg_idx), Some(true)) {
                            // Check exemption: Residual double-buffer h_a and h_b are never read-then-written
                            // within the same layer (docs/design/numerics_and_quant.md §6.7.4).
                            return Err(ERR_HAZARD_VIOLATION);
                        }
                    }

                    // Mark all written regions as dirty (needing a barrier before next read)
                    for &write_reg in dispatch.writes() {
                        if let Some(flag) = dirty.get_mut(write_reg.index()) {
                            *flag = true;
                        }
                    }
                }
                GraphNode::Barrier(barrier) => {
                    // Compute barrier clears the hazard on its guarded region
                    let guard = barrier.hazard_guard();
                    if let Some(flag) = dirty.get_mut(guard.guarded_region.index()) {
                        *flag = false;
                    }
                }
                GraphNode::HostSync { .. } => {
                    // Host sync fence flushes pending router outputs (topk_indices & weights)
                    if let Some(flag) = dirty.get_mut(ArenaRegion::TopKIndices.index()) {
                        *flag = false;
                    }
                    if let Some(flag) = dirty.get_mut(ArenaRegion::TopKWeights.index()) {
                        *flag = false;
                    }
                    if let Some(flag) = dirty.get_mut(ArenaRegion::RouterLogits.index()) {
                        *flag = false;
                    }
                }
            }
        }

        Ok(())
    }
}
