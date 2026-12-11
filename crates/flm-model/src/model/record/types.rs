//! Types, push constant structures, and error helpers for GPU decode recording.

use flm_common::LayerIdx;
use gpu_compute::Binding;

/// Push constants shared by `elementwise.wgsl` entry points (`add`, `clip_nan_guard`).
#[repr(C)]
#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
pub(super) struct ElementwiseParams {
    pub(super) num_elements: u32,
    pub(super) alpha: f32,
}

pub(super) use flm_ops::kernels::router::FusedRouterParams;

/// Push constants of `qmv.wgsl`.
#[repr(C)]
#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
pub(super) struct QmvParams {
    pub(super) out_features: u32,
    pub(super) in_features: u32,
}

/// Push constants of `gemv_lora.wgsl`.
#[repr(C)]
#[derive(Debug, Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
pub struct GemvLoraParams {
    /// Number of input features.
    pub in_features: u32,
    /// Number of output features.
    pub out_features: u32,
    /// `LoRA` rank dimension.
    pub rank: u32,
    /// `LoRA` scaling factor.
    pub scale: f32,
}

// The push constant blocks of `swiglu_down_proj.wgsl` and `gather_qmv.wgsl` are owned by the
// kernels that declare them. Re-exporting the canonical `flm-ops` definitions rather than
// restating them here is not a style preference: local copies of these structs silently drifted
// from the shaders once before, and the only symptom was a runtime parameter-size mismatch on
// device.
pub(super) use flm_ops::kernels::qgemm::{GatherQmvParams, SwigluDownProjParams};

/// Whether `moe_combine` overwrites its destination or accumulates onto it.
///
/// The shared expert writes `out_y` first (Trap T3), so the routed combine must accumulate.
/// When there is no shared expert (e.g. Mixtral with `shared_inter` == 0), Overwrite must be used.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum CombineMode {
    /// Overwrite the output buffer with weighted expert contributions.
    Overwrite,
    /// Add the weighted expert sum onto the existing contents of `out_y`.
    Accumulate,
}

impl CombineMode {
    pub(super) const fn as_u32(self) -> u32 {
        match self {
            Self::Overwrite => 0,
            Self::Accumulate => 1,
        }
    }
}

/// Named sub-regions of the scratch arena, so an exhausted arena says what it ran out of for.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub enum ScratchRegion {
    /// Output of a pre- or post-attention `RMSNorm`.
    Normalized,
    /// Attention block output, before the residual add.
    AttentionOut,
    /// MLP block output, before the residual add.
    MlpOut,
    /// Final `RMSNorm` output feeding the LM head.
    FinalNormed,
    /// MLA query down-projection result.
    MlaQueryLatent,
    /// MLA normalised query latent.
    MlaQueryNormed,
    /// MLA full query, all heads.
    MlaQueryFull,
    /// MLA key/value latent plus rope tail.
    MlaKvLatent,
    /// MLA attention output, all heads.
    MlaAttentionOut,
    /// MLA head gate.
    MlaHeadGate,
    /// KDA raw query projection.
    KdaQueryRaw,
    /// KDA raw key projection.
    KdaKeyRaw,
    /// KDA raw value projection.
    KdaValueRaw,
    /// KDA raw forget-gate projection.
    KdaForgetRaw,
    /// KDA raw write-strength projection.
    KdaBetaRaw,
    /// KDA raw output-gate projection.
    KdaGateRaw,
    /// KDA convolved query.
    KdaQueryConv,
    /// KDA convolved key.
    KdaKeyConv,
    /// KDA convolved value.
    KdaValueConv,
    /// KDA per-channel decay.
    KdaDecay,
    /// KDA per-head write strength.
    KdaBeta,
    /// KDA recurrence output.
    KdaSsmOut,
    /// KDA gated-norm output.
    KdaNormOut,
    /// Dense MLP gate projection.
    DenseGate,
    /// Dense MLP up projection.
    DenseUp,
    /// Dense MLP intermediate activation (`GeGLU` or unfused `SwiGLU` for `down_lora`).
    DenseAct,
    /// Router GEMV raw expert logits before group top-k selection (`L169.C.1`).
    RouterLogits,
    /// Router-selected expert indices.
    RouterIndices,
    /// Router-selected expert weights.
    RouterWeights,
    /// Routed-expert gate projections for all selected slots.
    ExpertGate,
    /// Routed-expert up projections for all selected slots.
    ExpertUp,
    /// Routed-expert outputs for all selected slots.
    ExpertOut,
    /// Shared-expert gate projection.
    SharedGate,
    /// Shared-expert up projection.
    SharedUp,
    /// GQA raw query projection.
    GqaQuery,
    /// GQA raw gate projection.
    GqaGate,
    /// GQA raw key projection.
    GqaKey,
    /// GQA raw value projection.
    GqaValue,
    /// GQA attention output, all heads.
    GqaAttnOut,
    /// `LoRA` delta adapter intermediate rank buffer ($h = A \cdot x$, 16 f32 words).
    LoraIntermediate,
    /// Stage-1 partial winner indices for multi-workgroup `sample_reduce`.
    SampleStage1Idxs,
    /// Stage-1 partial winner logits (`f32` bits) for multi-workgroup `sample_reduce`.
    SampleStage1Vals,
    /// Contiguous raw output of concatenated sibling projections (`qkv`, `gate_up`, `in_proj`).
    ConcatProjOut,
}

impl ScratchRegion {
    /// Return the static string identifier for this scratch region.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Normalized => "normalized",
            Self::AttentionOut => "attention_out",
            Self::MlpOut => "mlp_out",
            Self::FinalNormed => "final_normed",
            Self::MlaQueryLatent => "mla_query_latent",
            Self::MlaQueryNormed => "mla_query_normed",
            Self::MlaQueryFull => "mla_query_full",
            Self::MlaKvLatent => "mla_kv_latent",
            Self::MlaAttentionOut => "mla_attention_out",
            Self::MlaHeadGate => "mla_head_gate",
            Self::KdaQueryRaw => "kda_query_raw",
            Self::KdaKeyRaw => "kda_key_raw",
            Self::KdaValueRaw => "kda_value_raw",
            Self::KdaForgetRaw => "kda_forget_raw",
            Self::KdaBetaRaw => "kda_beta_raw",
            Self::KdaGateRaw => "kda_gate_raw",
            Self::KdaQueryConv => "kda_query_conv",
            Self::KdaKeyConv => "kda_key_conv",
            Self::KdaValueConv => "kda_value_conv",
            Self::KdaDecay => "kda_decay",
            Self::KdaBeta => "kda_beta",
            Self::KdaSsmOut => "kda_ssm_out",
            Self::KdaNormOut => "kda_norm_out",
            Self::DenseGate => "dense_gate",
            Self::DenseUp => "dense_up",
            Self::DenseAct => "dense_act",
            Self::RouterLogits => "router_logits",
            Self::RouterIndices => "router_indices",
            Self::RouterWeights => "router_weights",
            Self::ExpertGate => "expert_gate",
            Self::ExpertUp => "expert_up",
            Self::ExpertOut => "expert_out",
            Self::SharedGate => "shared_gate",
            Self::SharedUp => "shared_up",
            Self::GqaQuery => "gqa_query",
            Self::GqaGate => "gqa_gate",
            Self::GqaKey => "gqa_key",
            Self::GqaValue => "gqa_value",
            Self::GqaAttnOut => "gqa_attn_out",
            Self::LoraIntermediate => "lora_intermediate",
            Self::SampleStage1Idxs => "sample_stage1_idxs",
            Self::SampleStage1Vals => "sample_stage1_vals",
            Self::ConcatProjOut => "concat_proj_out",
        }
    }
}

/// The four device-resident state buffers a KDA layer updates in place.
pub(super) struct KdaConvBindings<'a> {
    pub(super) q: &'a dyn Binding,
    pub(super) k: &'a dyn Binding,
    pub(super) v: &'a dyn Binding,
    pub(super) ssm: &'a dyn Binding,
}

impl std::fmt::Debug for KdaConvBindings<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("KdaConvBindings")
            .field("q_bytes", &self.q.size_bytes())
            .field("k_bytes", &self.k.size_bytes())
            .field("v_bytes", &self.v.size_bytes())
            .field("ssm_bytes", &self.ssm.size_bytes())
            .finish()
    }
}

/// Name of a KDA, MLA, or GQA state buffer, for "not resident on the device" diagnostics.
pub(super) const GQA_KV_CACHE_STATE: &str = "GQA KV cache";
pub(super) const MLA_KV_CACHE_STATE: &str = "MLA latent KV cache";
pub(super) const KDA_CONV_Q_STATE: &str = "KDA query conv state";
pub(super) const KDA_CONV_K_STATE: &str = "KDA key conv state";
pub(super) const KDA_CONV_V_STATE: &str = "KDA value conv state";
pub(super) const KDA_RECURRENT_STATE: &str = "KDA recurrent state";

/// Name of a dimension that must fit in the `u32` a push constant carries.
pub(super) const HIDDEN_SIZE_DIMENSION: &str = "hidden_size";
pub(super) const ROUTING_GROUPS_DIMENSION: &str = "routing top-k groups";
pub(super) const SHARED_INTERMEDIATE_DIMENSION: &str = "shared expert intermediate_size";
pub(super) const EXPERT_INTERMEDIATE_DIMENSION: &str = "moe_intermediate_size";
pub(super) const TOP_K_DIMENSION: &str = "num_experts_per_tok";
pub(super) const NUM_EXPERTS_DIMENSION: &str = "num_routed_experts";
pub(super) const VOCAB_SIZE_DIMENSION: &str = "vocab_size";

pub(super) fn state_not_resident(layer: LayerIdx, state: &str) -> flm_common::Error {
    flm_common::Error::Compute(format!(
        "layer {}: {state} has no device allocation; call allocate_device before recording",
        layer.get()
    ))
}

pub(super) fn dimension_overflow(
    dimension: &str,
    err: std::num::TryFromIntError,
) -> flm_common::Error {
    flm_common::Error::Config(format!(
        "{dimension} does not fit in a u32 push constant: {err}"
    ))
}

#[derive(Clone, Copy)]
pub(super) struct ExpertGateUpDispatch<'d> {
    pub(super) in_x: &'d dyn Binding,
    pub(super) indices: &'d dyn Binding,
    pub(super) gate: &'d dyn Binding,
    pub(super) up: &'d dyn Binding,
    pub(super) inter_u32: u32,
    pub(super) slots: u32,
    pub(super) num_experts: u32,
}
