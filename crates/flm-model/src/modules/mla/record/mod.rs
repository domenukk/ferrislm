//! GPU command recording methods and bindings for Multi-Head Latent Attention (MLA).

mod dsa_cache;
mod rope_table;
mod splitk_lora;

pub use dsa_cache::{
    MlaDsaProjBindings, MlaDsaScratchBindings, dsa_indexer_key_copy_count,
    reset_dsa_indexer_key_copy_count,
};
use flm_ops::{kernels::ELEMENTWISE_WORKGROUP_SIZE, registry::KernelRegistry};
use gpu_compute::{Binding, CommandStream, ComputeKernel, Dispatch};
pub(crate) use splitk_lora::{DeviceMlaKvBLoraCache, DeviceMlaSplitKScratch};

pub use super::record_prefill::MlaPrefillKernels;
use crate::modules::{
    ComputeResultExt, FusedLoraProjKernels, ProjBindings, ProjDispatch, QuantProjBindings,
    dim_to_f32, mla::MlaAttention,
};

const ERR_HEAD_GATE_BINDINGS_MISSING: &str =
    "MLA head gate projection is configured but its device bindings are absent";
const ERR_HEAD_GATE_MODULE_MISSING: &str =
    "MLA head gate device bindings are present but the module has no g_proj";
const ERR_KV_B_DENSE_MISSING: &str =
    "MLA dense kv_b_weights binding is required when Q4 kv_b decode is inactive";
const ERR_CACHE_OFFSET_OVERFLOW: &str = "MLA KV cache byte offset overflow";
const DEFAULT_MLA_ROPE_THETA_F32: f32 = 10_000.0;

const DIM_HIDDEN_SIZE: &str = "hidden_size";
const DIM_Q_RANK: &str = "q_rank";
const DIM_Q_FULL: &str = "q_full_dim";
const DIM_KV_RANK: &str = "kv_rank";
const DIM_LATENT: &str = "latent_dim";
const DIM_V_FULL: &str = "v_dim";
const DIM_NUM_HEADS: &str = "num_heads";
const DIM_QK_HEAD: &str = "qk_head_dim";
const DIM_QK_ROPE_HEAD: &str = "qk_rope_head_dim";
const DIM_POS: &str = "pos";
const DIM_SEQ_LEN: &str = "seq_len";

/// Positional parameters for recording an MLA decode step.
#[derive(Debug, Clone, Copy)]
pub struct MlaRecordParams {
    /// Token position for rotary position embeddings.
    pub pos: usize,
    /// Total sequence length in the KV cache including the current token.
    pub seq_len: usize,
}

/// Split-K stage 0 (`ID_MLA_ABSORB_Q`), stage 1 (`ID_MLA_DECODE_SPLITK`), and stage 2 (`ID_MLA_DECODE_REDUCE`) kernel handles.
#[derive(Debug, Clone, Copy)]
pub struct MlaSplitKKernels<'a> {
    /// Stage 0 GPU query weight absorption kernel (`ID_MLA_ABSORB_Q`, `q_absorbed = concat(q_nope @ W_UK, q_rope)`).
    pub absorb_q: &'a dyn ComputeKernel,
    /// Stage 1 head-cooperative split-K scoring kernel (`ID_MLA_DECODE_SPLITK`).
    pub splitk: &'a dyn ComputeKernel,
    /// Stage 2 online log-sum-exp reduction kernel (`ID_MLA_DECODE_REDUCE`).
    pub reduce: &'a dyn ComputeKernel,
}

/// Scratch bindings for two-stage Split-K MLA decode (`seq_len >= MLA_SPLITK_TOKENS_PER_SPLIT`).
#[derive(Debug, Clone, Copy)]
pub struct MlaSplitKScratchBindings<'a> {
    /// Pre-projected query `q_absorbed[16, 576]`.
    pub q_absorbed: &'a dyn Binding,
    /// Per-split `(max_score, sum_exp)` buffer `[num_splits, 16, 2]`.
    pub partial_lse: &'a dyn Binding,
    /// Per-split weighted latent sum `[num_splits, 16, 512]`.
    pub partial_latent: &'a dyn Binding,
}

/// 4-bit quantized `kv_b_proj` decode kernel handles and compact `(w_q, packed_sb)` bindings.
#[derive(Debug, Clone, Copy)]
pub struct MlaQ4DecodeConfig<'a> {
    /// Single-split 4-bit MLA decode kernel (`ID_MLA_DECODE_Q4`).
    pub decode: &'a dyn ComputeKernel,
    /// Indexed DSA sparse 4-bit MLA decode kernel (`ID_MLA_DECODE_DSA_Q4`).
    pub decode_dsa: &'a dyn ComputeKernel,
    /// Stage 0 4-bit query absorption kernel (`ID_MLA_ABSORB_Q_Q4`).
    pub absorb_q: &'a dyn ComputeKernel,
    /// Stage 2 4-bit Split-K reduction + `W_UV` lowering kernel (`ID_MLA_DECODE_REDUCE_Q4`).
    pub reduce: &'a dyn ComputeKernel,
    /// Packed 4-bit `kv_b_proj` weights (`@binding(2)`).
    pub kv_b_wq: &'a dyn Binding,
    /// Packed `bf16x2` `(scale, bias)` words for `kv_b_proj` (`@binding(3)`).
    pub kv_b_packed_sb: &'a dyn Binding,
}

/// Concatenated `[q_a; kv_a]` or `[q_a; kv_a; g]` down-projection descriptor for single-token MLA decode.
#[derive(Debug, Clone, Copy)]
pub struct MlaFusedDownProj<'a> {
    /// Concatenated quantized projection weights.
    pub proj: ProjBindings<'a>,
    /// Contiguous output scratch buffer backing `q_a`, `kv_a` (and `head_gate` when `includes_gate`).
    pub output: &'a dyn Binding,
    /// True when `proj` and `output` include `g_proj` as the trailing `num_heads` rows.
    pub includes_gate: bool,
}

/// Layer-boundary fusion configuration for single-token MLA decode.
#[derive(Debug, Clone, Copy, Default)]
pub struct MlaLayerFusion<'a> {
    /// Optional concatenated `[q_a; kv_a]` / `[q_a; kv_a; g]` down-projection.
    pub fused_down: Option<MlaFusedDownProj<'a>>,
    /// Optional `(input_norm_weight, eps)` prologue fused into `fused_down` via `rmsnorm_qmv`.
    pub norm_prologue: Option<(&'a dyn Binding, f32)>,
    /// Accumulate `dense` output directly onto `out_y` (`QMV_ACCUMULATE_OUT_FLAG`).
    pub accumulate_out: bool,
    /// Optional device low-rank gate weights for `q_a_layernorm` (`GigaChat4` `GatedNorm`).
    pub q_a_gate: Option<&'a crate::modules::norm::GpuLowRankNormGate>,
    /// Optional device low-rank gate weights for `kv_a_layernorm` (`GigaChat4` `GatedNorm`).
    pub kv_a_gate: Option<&'a crate::modules::norm::GpuLowRankNormGate>,
    /// Optional non-aliasing scratch buffer `[kv_lora_rank]` required when `kv_a_gate.is_some()`.
    pub kv_normed: Option<&'a dyn Binding>,
}
/// Kernel handles required to record an [`MlaAttention`] execution into a [`gpu_compute::CommandRecorder`].
#[derive(Debug, Clone, Copy)]
pub struct MlaRecordKernels<'a> {
    /// 4-bit GEMV decode kernel (`qmv_4bit`).
    pub qmv: &'a dyn ComputeKernel,
    /// Optional fused `RMSNorm + QMV` kernel (`rmsnorm_qmv`).
    pub rmsnorm_qmv: Option<&'a dyn ComputeKernel>,
    /// Stage-1 `LoRA` down-projection batch kernel (`ID_LORA_DOWN_BATCH`).
    pub lora_down_batch: &'a dyn ComputeKernel,
    /// Stage-2 fused 4-bit `QMV` + `LoRA` epilogue kernel (`ID_QMV_LORA_EPILOGUE`).
    pub qmv_lora_epilogue: &'a dyn ComputeKernel,
    /// `RMSNorm` kernel (`rmsnorm`).
    pub rmsnorm: &'a dyn ComputeKernel,
    /// In-place `RMSNorm` kernel (`rmsnorm_inplace`) for latent/indexer norms without storage aliasing.
    pub rmsnorm_inplace: &'a dyn ComputeKernel,
    /// `RoPE` kernel (`rope_interleaved`).
    pub rope: &'a dyn ComputeKernel,
    /// MLA single-token decode kernel (`mla_decode`).
    pub mla_decode: &'a dyn ComputeKernel,
    /// 5-binding indexed Sparse MLA decode kernel (`mla_decode_dsa`, `L158.C.2`).
    pub mla_decode_dsa: &'a dyn ComputeKernel,
    /// Optional Split-K decode kernels selected when `seq_len >= MLA_SPLITK_TOKENS_PER_SPLIT`.
    pub splitk: Option<MlaSplitKKernels<'a>>,
    /// Optional 4-bit quantized `kv_b_proj` decode configuration.
    pub q4_decode: Option<MlaQ4DecodeConfig<'a>>,
    /// MLA multi-token prefill kernel (`mla_prefill`).
    pub mla_prefill: &'a dyn ComputeKernel,
    /// Optional absorbed + expanded crossover prefill kernels (`L110.B.1`).
    pub prefill_absorbed: Option<MlaPrefillKernels<'a>>,
    /// Head-wise output gating kernel (`gate_head`).
    pub gate_head: &'a dyn ComputeKernel,
    /// `LoRA` down-projection kernel (`gemv_lora_a`).
    pub gemv_lora_a: &'a dyn ComputeKernel,
    /// `LoRA` up-projection kernel (`gemv_lora_b_add`).
    pub gemv_lora_b_add: &'a dyn ComputeKernel,
    /// Optional split-precision `fp8_e4m3` latent + `bf16` RoPE decode kernel (`L103.G.1`).
    pub splitk_fp8_bf16: Option<&'a dyn ComputeKernel>,
    /// Active KV cache precision mode (`L103.G.1`).
    pub kv_precision: crate::modules::mla::cache::SplitKvPrecision,
    /// Optional DSA Lightning Indexer score kernel (`dsa_index_score`, `L140.B.3`).
    pub dsa_score: Option<&'a dyn ComputeKernel>,
    /// Optional DSA Lightning Indexer Top-K select kernel (`dsa_topk_select`, `L140.B.3`).
    pub dsa_topk: Option<&'a dyn ComputeKernel>,
    /// Optional DSA Lightning Indexer scratch bindings (`L140.B.3`).
    pub dsa_scratch: Option<MlaDsaScratchBindings<'a>>,
    /// Optional DSA Lightning Indexer projection bindings (`L158.C.2`).
    pub dsa_proj: Option<MlaDsaProjBindings<'a>>,
    /// Optional `[d_I]` single-step key scratch binding written before the $O(1)$ append into `k_f32` (`L172.B.2`).
    pub dsa_k_step: Option<&'a dyn Binding>,
}

impl<'a> MlaRecordKernels<'a> {
    /// Attach compiled absorbed + expanded crossover prefill kernels (`L110.B.1`).
    #[must_use]
    pub const fn with_prefill_absorbed(mut self, kernels: MlaPrefillKernels<'a>) -> Self {
        self.prefill_absorbed = Some(kernels);
        self
    }

    /// Attach 4-bit quantized `kv_b_proj` decode kernels and `(w_q, packed_sb)` bindings.
    #[must_use]
    pub const fn with_q4_decode(mut self, q4: MlaQ4DecodeConfig<'a>) -> Self {
        self.q4_decode = Some(q4);
        self
    }

    /// Construct [`MlaRecordKernels`] from `registry` with [`MlaPrefillKernels`] lazily compiled (`L110.B.1`).
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if compiling the absorbed/expanded prefill shaders fails.
    pub fn from_registry_with_prefill_absorbed(
        registry: &'a KernelRegistry,
    ) -> flm_common::Result<Self> {
        Ok(Self::from(registry).with_prefill_absorbed(MlaPrefillKernels::from_registry(registry)?))
    }

    /// Attach a compiled `mla_decode_splitk_fp8_bf16` kernel and activate `MlaLatentFp8RopeBf16` (`L103.G.1`).
    #[must_use]
    pub const fn with_splitk_fp8_bf16(mut self, kernel: &'a dyn ComputeKernel) -> Self {
        self.splitk_fp8_bf16 = Some(kernel);
        self.kv_precision = crate::modules::mla::cache::SplitKvPrecision::MlaLatentFp8RopeBf16;
        self
    }

    /// Attach compiled `DSA` Lightning Indexer kernels (`dsa_index_score` and `dsa_topk_select`, `L140.B.3`).
    #[must_use]
    pub const fn with_dsa_kernels(
        mut self,
        score: &'a dyn ComputeKernel,
        topk: &'a dyn ComputeKernel,
        scratch: Option<MlaDsaScratchBindings<'a>>,
    ) -> Self {
        self.dsa_score = Some(score);
        self.dsa_topk = Some(topk);
        self.dsa_scratch = scratch;
        self
    }

    /// Attach optional device-resident `DSA` Lightning Indexer projection weights (`L158.C.2`).
    #[must_use]
    pub const fn with_dsa_proj(mut self, proj: MlaDsaProjBindings<'a>) -> Self {
        self.dsa_proj = Some(proj);
        self
    }

    /// Attach the `[d_I]` single-token indexer key scratch buffer used prior to the $O(1)$ row append (`L172.B.2`).
    #[must_use]
    pub const fn with_dsa_k_step(mut self, k_step: &'a dyn Binding) -> Self {
        self.dsa_k_step = Some(k_step);
        self
    }

    /// Extract the fused `LoRA` projection kernel bundle (`L83.A.3`).
    #[must_use]
    pub const fn fused_lora_kernels(&self) -> FusedLoraProjKernels<'a> {
        FusedLoraProjKernels {
            qmv: self.qmv,
            lora_down_batch: self.lora_down_batch,
            qmv_lora_epilogue: self.qmv_lora_epilogue,
            gemv_lora_a: self.gemv_lora_a,
            gemv_lora_b_add: self.gemv_lora_b_add,
        }
    }
}

impl<'a> From<&'a KernelRegistry> for MlaRecordKernels<'a> {
    fn from(registry: &'a KernelRegistry) -> Self {
        Self {
            qmv: registry.qmv_4bit.as_ref(),
            rmsnorm_qmv: Some(registry.rmsnorm_qmv.as_ref()),
            lora_down_batch: registry.lora_down_batch.as_ref(),
            qmv_lora_epilogue: registry.qmv_lora_epilogue.as_ref(),
            rmsnorm: registry.rmsnorm.as_ref(),
            rmsnorm_inplace: registry.rmsnorm_inplace.as_ref(),
            rope: registry.rope_interleaved.as_ref(),
            mla_decode: registry.mla_decode.as_ref(),
            mla_decode_dsa: registry.mla_decode_dsa.as_ref(),
            splitk: Some(MlaSplitKKernels {
                absorb_q: registry.mla_absorb_q.as_ref(),
                splitk: registry.mla_decode_splitk.as_ref(),
                reduce: registry.mla_decode_reduce.as_ref(),
            }),
            q4_decode: None,
            mla_prefill: registry.mla_prefill.as_ref(),
            prefill_absorbed: None,
            gate_head: registry.gate_head.as_ref(),
            gemv_lora_a: registry.gemv_lora_a.as_ref(),
            gemv_lora_b_add: registry.gemv_lora_b_add.as_ref(),
            splitk_fp8_bf16: None,
            kv_precision: crate::modules::mla::cache::SplitKvPrecision::Bf16,
            dsa_score: None,
            dsa_topk: None,
            dsa_scratch: None,
            dsa_proj: None,
            dsa_k_step: None,
        }
    }
}

/// Head-wise output gate of an MLA block: its projection and the logits buffer it writes.
///
/// Present iff the module has a `g_proj` (Bailing); `DeepSeek` has none.
#[derive(Debug, Clone, Copy)]
pub struct MlaHeadGateBindings<'a> {
    /// Gate projection ($hidden\_size \to num\_heads$) with its optional `LoRA` delta.
    pub proj: ProjBindings<'a>,
    /// Scratch buffer for the gate logits ($num\_heads$).
    pub gate_buf: &'a dyn Binding,
}

/// Quantised projections of an MLA block, each with the `LoRA` delta it may carry.
#[derive(Debug, Clone, Copy)]
pub struct MlaProjBindings<'a> {
    /// Query down-projection ($hidden\_size \to q\_lora\_rank$).
    pub q_a: QuantProjBindings<'a>,
    /// Query up-projection ($q\_lora\_rank \to num\_heads \times qk\_head\_dim$).
    pub q_b: ProjBindings<'a>,
    /// KV down-projection ($hidden\_size \to kv\_lora\_rank + qk\_rope\_head\_dim$).
    pub kv_a: QuantProjBindings<'a>,
    /// Dense output projection ($num\_heads \times v\_head\_dim \to hidden\_size$).
    pub dense: ProjBindings<'a>,
    /// Optional head-wise output gate (absent in `DeepSeek`).
    pub head_gate: Option<MlaHeadGateBindings<'a>>,
}

/// `RMSNorm` scale vectors of an MLA block.
#[derive(Debug, Clone, Copy)]
pub struct MlaNormBindings<'a> {
    /// Query latent norm scale ($q\_lora\_rank$).
    pub q_a: &'a dyn Binding,
    /// KV latent norm scale ($kv\_lora\_rank$).
    pub kv_a: &'a dyn Binding,
}

/// Activation scratch buffers of one MLA layer.
#[derive(Debug, Clone, Copy)]
pub struct MlaScratchBindings<'a> {
    /// Query down-projection output ($q\_lora\_rank$).
    pub q_a: &'a dyn Binding,
    /// Normalised query latent ($q\_lora\_rank$).
    pub q_normed: &'a dyn Binding,
    /// Full query after up-projection and `RoPE` ($num\_heads \times qk\_head\_dim$).
    pub q_full: &'a dyn Binding,
    /// KV down-projection output ($kv\_lora\_rank + qk\_rope\_head\_dim$).
    pub kv_a: &'a dyn Binding,
    /// Attention output ($num\_heads \times v\_head\_dim$).
    pub attn_out: &'a dyn Binding,
    /// Optional Split-K partial buffers used when `seq_len >= MLA_SPLITK_TOKENS_PER_SPLIT`.
    pub splitk: Option<MlaSplitKScratchBindings<'a>>,
    /// Optional expanded KV scratch buffer `[total_seq, 4096]` used when `num_tokens >= 170` (`L110.B.1`).
    pub expanded_kv: Option<&'a dyn Binding>,
}

/// Buffer bindings required to record an [`MlaAttention`] execution into a [`gpu_compute::CommandRecorder`].
#[derive(Debug)]
pub struct MlaRecordBindings<'a> {
    /// Input activation vector $x$ ($hidden\_size$).
    pub in_x: &'a dyn Binding,
    /// Output buffer ($hidden\_size$).
    pub out_y: &'a dyn Binding,
    /// Quantised projections and their `LoRA` deltas.
    pub proj: MlaProjBindings<'a>,
    /// `RMSNorm` scale vectors.
    pub norms: MlaNormBindings<'a>,
    /// Activation scratch buffers.
    pub scratch: MlaScratchBindings<'a>,
    /// Latent KV cache buffer ($max\_seq\_len \times latent\_cache\_dim$).
    pub kv_cache: &'a dyn Binding,
    /// Optional dequantised KV up-projection weights ($num\_heads \times (qk\_nope + v) \times kv\_lora\_rank$),
    /// `None` when compact Q4 `kv_b` (`mla_decode_q4`) is active and `kv_b_dense` has not materialized (`L180.A`).
    pub kv_b_weights: Option<&'a dyn Binding>,
    /// Rank-sized `LoRA` intermediate scratch; required iff any projection carries a delta.
    pub lora_scratch: Option<&'a dyn Binding>,
}

impl<'a> MlaRecordBindings<'a> {
    /// Returns the dense `kv_b_weights` binding or an error if absent.
    ///
    /// # Errors
    /// Returns [`flm_common::Error::Config`] if `kv_b_weights` is `None`.
    pub fn require_kv_b_weights(&self) -> flm_common::Result<&'a dyn Binding> {
        self.kv_b_weights
            .ok_or_else(|| flm_common::Error::Config(ERR_KV_B_DENSE_MISSING.to_owned()))
    }

    /// Returns the 4-binding array used for dense core MLA decode/prefill attention dispatches.
    ///
    /// # Errors
    /// Returns [`flm_common::Error::Config`] if `kv_b_weights` is `None`.
    pub fn core_attn_bindings(&self) -> flm_common::Result<[&'a dyn Binding; 4]> {
        Ok([
            self.scratch.q_full,
            self.kv_cache,
            self.require_kv_b_weights()?,
            self.scratch.attn_out,
        ])
    }
}

#[repr(C)]
#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
pub(super) struct NormParams {
    pub(super) hidden_dim: u32,
    pub(super) eps: f32,
}

#[repr(C)]
#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct MlaParams {
    pub(crate) seq_len: u32,
    pub(crate) num_heads: u32,
    pub(crate) scale: f32,
}

#[repr(C)]
#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
struct ElementwiseParams {
    num_elements: u32,
    alpha: f32,
}

/// Dimensions of one MLA block as the kernels see them, validated once per record call.
#[derive(Clone, Copy)]
pub(crate) struct MlaDims {
    pub(crate) hidden: u32,
    pub(crate) q_rank: u32,
    pub(crate) q_full: u32,
    pub(crate) kv_rank: u32,
    pub(crate) latent: u32,
    pub(crate) v_full: u32,
    pub(crate) num_heads: u32,
    pub(crate) qk_head_dim: u32,
}

pub(crate) fn dim_u32(value: usize, what: &str) -> flm_common::Result<u32> {
    u32::try_from(value).map_err(|e| flm_common::Error::Config(format!("{what} overflow: {e}")))
}

pub(super) fn rope_theta_f32(raw_theta: f64) -> f32 {
    if !raw_theta.is_finite() || raw_theta <= 0.0 {
        return DEFAULT_MLA_ROPE_THETA_F32;
    }
    let converted = flm_common::sampling::f64_to_f32_lossy(raw_theta, DEFAULT_MLA_ROPE_THETA_F32);
    if converted.is_finite() && converted > 0.0 {
        converted
    } else {
        DEFAULT_MLA_ROPE_THETA_F32
    }
}

impl MlaAttention {
    pub(crate) fn dims(&self) -> flm_common::Result<MlaDims> {
        Ok(MlaDims {
            hidden: dim_u32(self.hidden_size, DIM_HIDDEN_SIZE)?,
            q_rank: dim_u32(self.q_a_layernorm.dim, DIM_Q_RANK)?,
            q_full: dim_u32(self.num_heads.saturating_mul(self.qk_head_dim), DIM_Q_FULL)?,
            kv_rank: dim_u32(self.kv_a_layernorm.dim, DIM_KV_RANK)?,
            latent: dim_u32(
                self.kv_a_layernorm
                    .dim
                    .saturating_add(self.qk_rope_head_dim),
                DIM_LATENT,
            )?,
            v_full: dim_u32(self.num_heads.saturating_mul(self.v_head_dim), DIM_V_FULL)?,
            num_heads: dim_u32(self.num_heads, DIM_NUM_HEADS)?,
            qk_head_dim: dim_u32(self.qk_head_dim, DIM_QK_HEAD)?,
        })
    }

    /// Fused Query and KV down-projections, `RMSNorm`, and up-projection.
    fn record_q_and_kv_projections(
        &self,
        cmd: &mut CommandStream,
        kernels: &MlaRecordKernels<'_>,
        bindings: &MlaRecordBindings<'_>,
        dims: MlaDims,
        fusion: MlaLayerFusion<'_>,
    ) -> flm_common::Result<()> {
        let fused_down = fusion.fused_down.filter(|down| {
            !self.has_active_lora()
                && (!down.includes_gate
                    || (self.g_lora.is_none()
                        && bindings
                            .proj
                            .head_gate
                            .is_some_and(|g| g.proj.lora.is_none())))
        });
        if let Some(down) = fused_down {
            let out_features = if down.includes_gate {
                dims.q_rank
                    .saturating_add(dims.latent)
                    .saturating_add(dims.num_heads)
            } else {
                dims.q_rank.saturating_add(dims.latent)
            };
            let single = ProjDispatch {
                proj: down.proj,
                lora: None,
                input: bindings.in_x,
                output: down.output,
                in_features: dims.hidden,
                out_features,
            };
            if let Some((norm_w, eps)) = fusion.norm_prologue {
                let rmsnorm_qmv = kernels.rmsnorm_qmv.ok_or_else(|| {
                    flm_common::Error::Config(
                        "MLA norm_prologue requires rmsnorm_qmv kernel".to_owned(),
                    )
                })?;
                single.record_rmsnorm_qmv(cmd, rmsnorm_qmv, norm_w, eps)?;
            } else {
                ProjDispatch::record_fused_lora_proj_group(
                    cmd,
                    &kernels.fused_lora_kernels(),
                    bindings.lora_scratch,
                    core::slice::from_ref(&single),
                )?;
            }
        } else {
            if fusion.norm_prologue.is_some() {
                return Err(flm_common::Error::Config(
                    "MLA norm_prologue requires concatenated down-projection without active LoRA"
                        .to_owned(),
                ));
            }
            let down_projs = [
                ProjDispatch {
                    proj: ProjBindings::base(bindings.proj.q_a),
                    lora: None,
                    input: bindings.in_x,
                    output: bindings.scratch.q_a,
                    in_features: dims.hidden,
                    out_features: dims.q_rank,
                },
                ProjDispatch {
                    proj: ProjBindings::base(bindings.proj.kv_a),
                    lora: None,
                    input: bindings.in_x,
                    output: bindings.scratch.kv_a,
                    in_features: dims.hidden,
                    out_features: dims.latent,
                },
            ];
            ProjDispatch::record_fused_lora_proj_group(
                cmd,
                &kernels.fused_lora_kernels(),
                bindings.lora_scratch,
                &down_projs,
            )?;
        }

        let can_fuse_qb_norm = self.q_b_lora.is_none()
            && bindings.proj.q_b.lora.is_none()
            && !self.q_a_layernorm.has_lowrank_gate()
            && !self.kv_a_layernorm.has_lowrank_gate()
            && fusion.q_a_gate.is_none()
            && fusion.kv_a_gate.is_none()
            && self.q_b_proj.group_size == crate::constants::QUANT_GROUP_SIZE
            && self
                .q_b_proj
                .in_features
                .is_multiple_of(crate::constants::QUANT_GROUP_SIZE)
            && self.dsa_indexer.is_none()
            && kernels.dsa_score.is_none()
            && kernels.dsa_proj.is_none()
            && kernels.kv_precision
                != crate::modules::mla::cache::SplitKvPrecision::MlaLatentFp8RopeBf16;

        if can_fuse_qb_norm && let Some(rmsnorm_qmv) = kernels.rmsnorm_qmv {
            let kv_norm = NormParams {
                hidden_dim: dims.kv_rank,
                eps: self.kv_a_layernorm.eps,
            };
            cmd.dispatch_with(
                kernels.rmsnorm_inplace,
                Dispatch::x(1),
                &[bindings.scratch.kv_a, bindings.norms.kv_a],
                bytemuck::bytes_of(&kv_norm),
            )
            .compute()?;
            return ProjDispatch {
                proj: bindings.proj.q_b,
                lora: None,
                input: bindings.scratch.q_a,
                output: bindings.scratch.q_full,
                in_features: dims.q_rank,
                out_features: dims.q_full,
            }
            .record_rmsnorm_qmv(
                cmd,
                rmsnorm_qmv,
                bindings.norms.q_a,
                self.q_a_layernorm.eps,
            );
        }

        rope_table::record_mla_norms_and_qb(self, cmd, kernels, bindings, dims, fusion)
    }

    /// `RoPE` on query and latent key, followed by zero-blit compute KV cache write (`L169.C.2`).
    fn record_rope_and_kv_cache_write(
        &self,
        cmd: &mut CommandStream,
        kernels: &MlaRecordKernels<'_>,
        bindings: &MlaRecordBindings<'_>,
        dims: MlaDims,
        pos: usize,
        pos_u32: u32,
    ) -> flm_common::Result<()> {
        rope_table::record_mla_rope(self, cmd, kernels, bindings, dims, pos_u32)?;

        if kernels.kv_precision == crate::modules::mla::cache::SplitKvPrecision::WhtKv4 {
            return crate::modules::mla::wht_cache::record_mla_wht_kv4_cache_write(
                cmd,
                bindings.scratch.kv_a,
                bindings.kv_cache,
                self.token_dims(),
                pos,
            );
        }

        let latent_dim = self.kv_a_layernorm.dim + self.qk_rope_head_dim;
        let cache_elem_offset = pos
            .checked_mul(latent_dim)
            .ok_or_else(|| flm_common::Error::Config(ERR_CACHE_OFFSET_OVERFLOW.to_owned()))?;
        let cache_elem_offset_u32 = u32::try_from(cache_elem_offset)
            .map_err(|e| flm_common::Error::Config(format!("{ERR_CACHE_OFFSET_OVERFLOW}: {e}")))?;
        let write_kernel =
            flm_ops::kernels::kv_precision::get_or_compile_kv_cache_write_f32_kernel(cmd.device())?;
        let write_params = flm_ops::kernels::kv_precision::KvCacheWriteF32Params {
            num_elements: dims.latent,
            dst_offset_a: cache_elem_offset_u32,
            dst_offset_b: 0,
            write_second: 0,
        };
        let workgroups_x = dims
            .latent
            .div_ceil(flm_ops::kernels::kv_precision::KV_CACHE_WRITE_WORKGROUP_SIZE);
        cmd.dispatch_with(
            write_kernel.as_ref(),
            Dispatch::x(workgroups_x),
            &[
                bindings.scratch.kv_a,
                bindings.scratch.kv_a,
                bindings.kv_cache,
            ],
            bytemuck::bytes_of(&write_params),
        )
        .compute()?;
        cmd.barrier_compute().compute()
    }

    /// Returns `true` when `seq_len` reaches the Split-K threshold (`MLA_SPLITK_TOKENS_PER_SPLIT`).
    #[must_use]
    pub const fn uses_splitk_decode(seq_len: usize) -> bool {
        seq_len >= flm_ops::kernels::mla::MLA_SPLITK_TOKENS_PER_SPLIT
    }

    /// Compile the split-precision `MlaLatentFp8RopeBf16` decode kernel (`L103.G.1`).
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if shader template expansion or pipeline compilation fails.
    pub fn compile_splitk_fp8_bf16_kernel(
        device: &dyn gpu_compute::ComputeDevice,
    ) -> flm_common::Result<std::sync::Arc<dyn ComputeKernel>> {
        flm_ops::kernels::mla::compile_mla_decode_splitk_fp8_bf16_kernel(device)
    }

    /// Attention against the latent cache, then the optional head gate.
    fn record_mla_core_and_gate(
        &self,
        cmd: &mut CommandStream,
        kernels: &MlaRecordKernels<'_>,
        bindings: &MlaRecordBindings<'_>,
        dims: MlaDims,
        seq_len_u32: u32,
        gate_preprojected: bool,
    ) -> flm_common::Result<()> {
        #[repr(C)]
        #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
        struct LocalMlaSplitKvDecodeParams {
            seq_len: u32,
            latent_dim: u32,
            rope_dim: u32,
            inv_sqrt_d_bits: u32,
        }

        let seq_len_usize = seq_len_u32 as usize;
        if kernels.kv_precision == crate::modules::mla::cache::SplitKvPrecision::WhtKv4 {
            let dsa_selected = if let Some(dsa_scratch) = kernels.dsa_scratch.as_ref() {
                self.record_dsa_scratch_inputs(
                    cmd,
                    kernels,
                    bindings,
                    dsa_scratch,
                    dims,
                    seq_len_usize,
                )?;
                let topk_cap = self
                    .dsa_indexer
                    .as_ref()
                    .map_or(usize::MAX, |idx| idx.spec.index_topk as usize);
                if seq_len_usize > topk_cap
                    && let (Some(score_k), Some(topk_k)) = (kernels.dsa_score, kernels.dsa_topk)
                {
                    let sel = self.record_dsa_indexer_topk(
                        cmd,
                        (score_k, topk_k),
                        dsa_scratch.score_bindings(),
                        dsa_scratch.out_pos,
                        seq_len_usize,
                        false,
                    )?;
                    Some((dsa_scratch.out_pos, sel))
                } else {
                    None
                }
            } else {
                None
            };
            crate::modules::mla::wht_cache::record_mla_layer_wht_kv4_decode(
                self,
                cmd,
                kernels,
                bindings,
                dims.num_heads,
                seq_len_u32,
                dsa_selected,
            )?;
        } else if let (Some(score_k), Some(topk_k), Some(dsa_scratch)) = (
            kernels.dsa_score,
            kernels.dsa_topk,
            kernels.dsa_scratch.as_ref(),
        ) {
            self.record_dsa_scratch_inputs(
                cmd,
                kernels,
                bindings,
                dsa_scratch,
                dims,
                seq_len_usize,
            )?;
            let selected_count = self.record_dsa_indexer_topk(
                cmd,
                (score_k, topk_k),
                dsa_scratch.score_bindings(),
                dsa_scratch.out_pos,
                seq_len_usize,
                false,
            )?;
            let mla_params = MlaParams {
                seq_len: selected_count,
                num_heads: dims.num_heads,
                scale: self.scale,
            };
            if let Some(q4) = kernels.q4_decode {
                cmd.dispatch_with(
                    q4.decode_dsa,
                    Dispatch::linear(dims.num_heads),
                    &[
                        bindings.scratch.q_full,
                        bindings.kv_cache,
                        q4.kv_b_wq,
                        q4.kv_b_packed_sb,
                        bindings.scratch.attn_out,
                        dsa_scratch.out_pos,
                    ],
                    bytemuck::bytes_of(&mla_params),
                )
                .compute()?;
            } else {
                let dsa_bindings = [
                    bindings.scratch.q_full,
                    bindings.kv_cache,
                    bindings.require_kv_b_weights()?,
                    bindings.scratch.attn_out,
                    dsa_scratch.out_pos,
                ];
                cmd.dispatch_with(
                    kernels.mla_decode_dsa,
                    Dispatch::linear(dims.num_heads),
                    &dsa_bindings,
                    bytemuck::bytes_of(&mla_params),
                )
                .compute()?;
            }
            cmd.barrier_compute().compute()?;
        } else if kernels.kv_precision
            == crate::modules::mla::cache::SplitKvPrecision::MlaLatentFp8RopeBf16
            && let Some(fp8_bf16_kernel) = kernels.splitk_fp8_bf16
        {
            let rope_dim_u32 = dim_u32(self.qk_rope_head_dim, DIM_QK_ROPE_HEAD)?;
            let split_kv_params = LocalMlaSplitKvDecodeParams {
                seq_len: seq_len_u32,
                latent_dim: dims.kv_rank,
                rope_dim: rope_dim_u32,
                inv_sqrt_d_bits: self.scale.to_bits(),
            };
            cmd.dispatch_with(
                fp8_bf16_kernel,
                Dispatch::linear(1),
                &[
                    bindings.scratch.q_normed,
                    bindings.scratch.q_full,
                    bindings.kv_cache,
                    bindings.norms.kv_a,
                    bindings.kv_cache,
                    bindings.scratch.attn_out,
                ],
                bytemuck::bytes_of(&split_kv_params),
            )
            .compute()?;
            cmd.barrier_compute().compute()?;
        } else if let Some(sk_kernels) = kernels.splitk
            && ((Self::uses_splitk_decode(seq_len_usize) && bindings.scratch.splitk.is_some())
                || (self.kv_b_lora.is_some()
                    && kernels.q4_decode.is_some()
                    && self.is_standard_dims()))
        {
            self.record_mla_splitk_core(cmd, kernels, sk_kernels, bindings, dims, seq_len_u32)?;
        } else {
            let mla_params = MlaParams {
                seq_len: seq_len_u32,
                num_heads: dims.num_heads,
                scale: self.scale,
            };
            if let Some(q4) = kernels.q4_decode
                && self.kv_b_lora.is_none()
            {
                cmd.dispatch_with(
                    q4.decode,
                    Dispatch::linear(dims.num_heads),
                    &[
                        bindings.scratch.q_full,
                        bindings.kv_cache,
                        q4.kv_b_wq,
                        q4.kv_b_packed_sb,
                        bindings.scratch.attn_out,
                    ],
                    bytemuck::bytes_of(&mla_params),
                )
                .compute()?;
            } else {
                let attn_binds = bindings.core_attn_bindings()?;
                cmd.dispatch_with(
                    kernels.mla_decode,
                    Dispatch::linear(dims.num_heads),
                    &attn_binds,
                    bytemuck::bytes_of(&mla_params),
                )
                .compute()?;
            }
            cmd.barrier_compute().compute()?;
        }

        self.record_head_gate(cmd, kernels, bindings, dims, gate_preprojected)
    }

    /// High-occupancy Split-K MLA decode (`64` tok/split up to `64` splits) with optional
    /// additive low-rank `kv_b_lora` Q4 absorption (`absorb_q [+ LoRA] -> splitk -> reduce [+ LoRA]`).
    fn record_mla_splitk_core(
        &self,
        cmd: &mut CommandStream,
        kernels: &MlaRecordKernels<'_>,
        sk_kernels: MlaSplitKKernels<'_>,
        bindings: &MlaRecordBindings<'_>,
        dims: MlaDims,
        seq_len_u32: u32,
    ) -> flm_common::Result<()> {
        debug_assert!(
            sk_kernels.absorb_q.id() == flm_ops::kernels::mla::ID_MLA_ABSORB_Q
                && sk_kernels.splitk.id() == flm_ops::kernels::mla::ID_MLA_DECODE_SPLITK
                && sk_kernels.reduce.id() == flm_ops::kernels::mla::ID_MLA_DECODE_REDUCE
        );
        let num_splits =
            flm_ops::kernels::mla::MlaSplitKParams::high_occupancy_splits(seq_len_u32 as usize);
        let caller_fits = bindings.scratch.splitk.is_some_and(|sk| {
            DeviceMlaSplitKScratch::bindings_fit_splits(
                sk.partial_lse,
                sk.partial_latent,
                num_splits,
            )
        });
        let owned_scratch = if caller_fits {
            None
        } else {
            Some(self.splitk_scratch.buffers_for(cmd.device())?)
        };
        let (q_absorbed, partial_lse, partial_latent): (&dyn Binding, &dyn Binding, &dyn Binding) =
            match (bindings.scratch.splitk, owned_scratch.as_ref()) {
                (Some(sk), None) => (sk.q_absorbed, sk.partial_lse, sk.partial_latent),
                (Some(sk), Some(owned)) => {
                    (sk.q_absorbed, &owned.partial_lse, &owned.partial_latent)
                }
                (None, Some(owned)) => {
                    (&owned.q_absorbed, &owned.partial_lse, &owned.partial_latent)
                }
                (None, None) => return Ok(()),
            };

        let kv_b_lora_dev = if kernels.q4_decode.is_some()
            && let Some(ref lora) = self.kv_b_lora
        {
            Some(self.kv_b_lora_cache.get_or_upload(cmd.device(), lora)?)
        } else {
            None
        };

        let absorb_params = flm_ops::kernels::mla::MlaParams {
            seq_len: seq_len_u32,
            num_heads: dims.num_heads,
            scale: self.scale,
        };
        if let Some(q4) = kernels.q4_decode {
            cmd.dispatch_with(
                q4.absorb_q,
                Dispatch::linear(dims.num_heads),
                &[
                    bindings.scratch.q_full,
                    bindings.kv_cache,
                    q4.kv_b_wq,
                    q4.kv_b_packed_sb,
                    q_absorbed,
                ],
                bytemuck::bytes_of(&absorb_params),
            )
            .compute()?;
        } else {
            cmd.dispatch_with(
                sk_kernels.absorb_q,
                Dispatch::linear(dims.num_heads),
                &[
                    bindings.scratch.q_full,
                    bindings.kv_cache,
                    bindings.require_kv_b_weights()?,
                    q_absorbed,
                ],
                bytemuck::bytes_of(&absorb_params),
            )
            .compute()?;
        }
        cmd.barrier_compute().compute()?;

        if let Some(ref lora_dev) = kv_b_lora_dev {
            lora_dev.record_absorb_q_delta(
                cmd,
                (kernels.gemv_lora_a, kernels.gemv_lora_b_add),
                bindings.scratch.q_full,
                q_absorbed,
            )?;
        }

        let num_splits_u32 = u32::try_from(num_splits)
            .map_err(|e| flm_common::Error::Compute(format!("num_splits overflow: {e}")))?;
        let splitk_params = flm_ops::kernels::mla::MlaSplitKParams {
            seq_len: seq_len_u32,
            num_splits: num_splits_u32,
            scale: self.scale,
            pad0: flm_ops::kernels::mla::MlaSplitKParams::HIGH_OCCUPANCY_TOKENS_PER_SPLIT_U32,
        };
        cmd.dispatch_with(
            sk_kernels.splitk,
            Dispatch::linear(num_splits_u32),
            &[q_absorbed, bindings.kv_cache, partial_lse, partial_latent],
            bytemuck::bytes_of(&splitk_params),
        )
        .compute()?;
        cmd.barrier_compute().compute()?;

        let reduce_params = flm_ops::kernels::mla::MlaReduceParams {
            num_splits: num_splits_u32,
            num_heads: dims.num_heads,
            pad0: flm_ops::kernels::mla::MlaSplitKParams::HIGH_OCCUPANCY_TOKENS_PER_SPLIT_U32,
            pad1: flm_ops::kernels::mla::MlaReduceParams::MODE_DENSE_UV,
        };
        if let Some(q4) = kernels.q4_decode {
            cmd.dispatch_with(
                q4.reduce,
                Dispatch::linear(dims.num_heads),
                &[
                    partial_lse,
                    partial_latent,
                    q4.kv_b_wq,
                    q4.kv_b_packed_sb,
                    bindings.scratch.attn_out,
                ],
                bytemuck::bytes_of(&reduce_params),
            )
            .compute()?;
        } else {
            cmd.dispatch_with(
                sk_kernels.reduce,
                Dispatch::linear(dims.num_heads),
                &[
                    partial_lse,
                    partial_latent,
                    bindings.require_kv_b_weights()?,
                    bindings.scratch.attn_out,
                ],
                bytemuck::bytes_of(&reduce_params),
            )
            .compute()?;
        }
        if let Some(ref lora_dev) = kv_b_lora_dev {
            let latent_reduce_params = flm_ops::kernels::mla::MlaReduceParams {
                num_splits: num_splits_u32,
                num_heads: dims.num_heads,
                pad0: flm_ops::kernels::mla::MlaSplitKParams::HIGH_OCCUPANCY_TOKENS_PER_SPLIT_U32,
                pad1: flm_ops::kernels::mla::MlaReduceParams::MODE_LATENT_ONLY,
            };
            cmd.dispatch_with(
                sk_kernels.reduce,
                Dispatch::linear(dims.num_heads),
                &[
                    partial_lse,
                    partial_latent,
                    partial_lse,
                    &lora_dev.c_weighted_buf,
                ],
                bytemuck::bytes_of(&latent_reduce_params),
            )
            .compute()?;
            cmd.barrier_compute().compute()?;
            lora_dev.record_value_out_delta(
                cmd,
                (kernels.gemv_lora_a, kernels.gemv_lora_b_add),
                bindings.scratch.attn_out,
            )?;
            return Ok(());
        }
        cmd.barrier_compute().compute()
    }

    /// Head gate: `gate = g_proj(x)` (+ `LoRA`) unless pre-projected, then `attn_out *= sigmoid(gate)` per head.
    fn record_head_gate(
        &self,
        cmd: &mut CommandStream,
        kernels: &MlaRecordKernels<'_>,
        bindings: &MlaRecordBindings<'_>,
        dims: MlaDims,
        gate_preprojected: bool,
    ) -> flm_common::Result<()> {
        let (g_proj, gate) = match (self.g_proj.as_ref(), bindings.proj.head_gate) {
            (None, None) => return Ok(()),
            (Some(gp), Some(gate)) => (gp, gate),
            (Some(_), None) => {
                return Err(flm_common::Error::Config(
                    ERR_HEAD_GATE_BINDINGS_MISSING.to_owned(),
                ));
            }
            (None, Some(_)) => {
                return Err(flm_common::Error::Config(
                    ERR_HEAD_GATE_MODULE_MISSING.to_owned(),
                ));
            }
        };
        let gate_dim = dim_u32(g_proj.out_features, "mla_gate_dim")?;
        if !gate_preprojected {
            ProjDispatch {
                proj: gate.proj,
                lora: self.g_lora.as_ref(),
                input: bindings.in_x,
                output: gate.gate_buf,
                in_features: dims.hidden,
                out_features: gate_dim,
            }
            .record_fused_proj(
                cmd,
                &kernels.fused_lora_kernels(),
                bindings.lora_scratch,
            )?;
        }
        let alpha = if gate_dim == dims.v_full {
            1.0_f32
        } else {
            dim_to_f32(self.v_head_dim)?
        };
        let gate_params = ElementwiseParams {
            num_elements: dims.v_full,
            alpha,
        };
        cmd.dispatch_with(
            kernels.gate_head,
            Dispatch::linear(dims.v_full.div_ceil(ELEMENTWISE_WORKGROUP_SIZE)),
            &[gate.gate_buf, bindings.scratch.attn_out],
            bytemuck::bytes_of(&gate_params),
        )
        .compute()?;
        cmd.barrier_compute().compute()
    }

    /// Record GPU decode execution for MLA attention with optional layer-boundary fusion.
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if dispatch recording or barrier submission fails.
    pub fn record_decode_with_fusion(
        &self,
        cmd: &mut CommandStream,
        kernels: &MlaRecordKernels<'_>,
        bindings: &MlaRecordBindings<'_>,
        params: MlaRecordParams,
        fusion: MlaLayerFusion<'_>,
    ) -> flm_common::Result<()> {
        let dims = self.dims()?;
        let pos_u32 = dim_u32(params.pos, DIM_POS)?;
        let seq_len_u32 = dim_u32(params.seq_len, DIM_SEQ_LEN)?;
        let profiling = crate::model::profile::is_attention_subspan_profiling_active();
        let gate_preprojected = fusion.fused_down.is_some_and(|d| d.includes_gate)
            && !self.has_active_lora()
            && self.g_lora.is_none()
            && bindings
                .proj
                .head_gate
                .is_some_and(|g| g.proj.lora.is_none());
        self.record_q_and_kv_projections(cmd, kernels, bindings, dims, fusion)?;
        let qkv_end = if profiling {
            Some(
                cmd.timestamp(crate::model::profile::TS_ATTN_QKV_END)
                    .compute()?,
            )
        } else {
            None
        };
        self.record_rope_and_kv_cache_write(cmd, kernels, bindings, dims, params.pos, pos_u32)?;
        let rope_kv_end = if profiling {
            Some(
                cmd.timestamp(crate::model::profile::TS_ATTN_ROPE_KV_END)
                    .compute()?,
            )
        } else {
            None
        };
        self.record_mla_core_and_gate(
            cmd,
            kernels,
            bindings,
            dims,
            seq_len_u32,
            gate_preprojected,
        )?;
        if let (Some(qkv_end), Some(rope_kv_end)) = (qkv_end, rope_kv_end) {
            let core_end = cmd
                .timestamp(crate::model::profile::TS_ATTN_CORE_END)
                .compute()?;
            crate::model::profile::set_active_attention_subspan_queries(
                crate::model::profile::AttentionSubspanQueries {
                    qkv_end,
                    rope_kv_end,
                    core_end,
                },
            );
        }
        let dense_out_features = if fusion.accumulate_out
            && self.dense_lora.is_none()
            && bindings.proj.dense.lora.is_none()
        {
            dims.hidden | flm_ops::kernels::qgemm::QMV_ACCUMULATE_OUT_FLAG
        } else {
            dims.hidden
        };
        ProjDispatch {
            proj: bindings.proj.dense,
            lora: self.dense_lora.as_ref(),
            input: bindings.scratch.attn_out,
            output: bindings.out_y,
            in_features: dims.v_full,
            out_features: dense_out_features,
        }
        .record_fused_proj(cmd, &kernels.fused_lora_kernels(), bindings.lora_scratch)
    }

    /// Record GPU decode execution for MLA attention (Q/KV projections, MLA decode, gate, dense).
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if dispatch recording or barrier submission fails.
    pub fn record_decode(
        &self,
        cmd: &mut CommandStream,
        kernels: &MlaRecordKernels<'_>,
        bindings: &MlaRecordBindings<'_>,
        params: MlaRecordParams,
    ) -> flm_common::Result<()> {
        self.record_decode_with_fusion(cmd, kernels, bindings, params, MlaLayerFusion::default())
    }

    /// Record single-token GPU decode execution for MLA attention.
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if dispatch recording or barrier submission fails.
    pub fn record(
        &self,
        cmd: &mut CommandStream,
        kernels: &MlaRecordKernels<'_>,
        bindings: &MlaRecordBindings<'_>,
        params: MlaRecordParams,
    ) -> flm_common::Result<()> {
        self.record_decode(cmd, kernels, bindings, params)
    }
}
