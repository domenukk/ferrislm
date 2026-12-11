//! Multi-Head Latent Attention (MLA) with compressed latent KV cache.

pub mod cache;
mod cache_views;
pub mod dsa;
pub mod dsa_gpu;
mod layout;
mod mrope_cpu;
pub mod record;
pub mod record_prefill;
pub mod split_cache;
pub(crate) mod wht_cache;

pub use cache::{MlaKvCache, MlaKvEntry, MlaKvPage, PAGE_TOKENS};
pub use cache_views::MlaTokenView;
pub use dsa::{
    DEFAULT_DSA_INDEX_HEAD_DIM, DEFAULT_DSA_INDEX_N_HEADS, DEFAULT_DSA_INDEX_TOPK,
    DSA_INDEX_SCORE_WORKGROUP_SIZE, DSA_TOPK_SELECT_WORKGROUP_SIZE, DsaIndexScoreParams,
    DsaLightningIndexer, DsaSpec, DsaTopkSelectParams, ID_DSA_INDEX_SCORE, ID_DSA_TOPK_SELECT,
    IndexerKvCache, compile_dsa_index_score_kernel, compile_dsa_topk_select_kernel,
    dispatch_dsa_index_score_gpu, dispatch_dsa_topk_select_gpu, dsa_index_score,
    dsa_index_score_f32, dsa_topk_select, gather_sparse_mla_latents, mla_sparse_decode_cpu,
    record_dsa_index_score, record_dsa_topk_select,
};
use flm_common::MlaSpec;
pub use layout::{MlaKvLayout, MlaTokenDims};
pub use record::{
    MlaDsaScratchBindings, MlaFusedDownProj, MlaHeadGateBindings, MlaLayerFusion, MlaNormBindings,
    MlaPrefillKernels, MlaProjBindings, MlaQ4DecodeConfig, MlaRecordBindings, MlaRecordKernels,
    MlaRecordParams, MlaScratchBindings, MlaSplitKKernels, MlaSplitKScratchBindings,
};
pub use split_cache::{MlaSplitKvEntry, MlaSplitKvMultiLayerCache};

use crate::modules::{
    dim_to_f32, gqa::cache::KeyRope, linear::QuantLinear, lora::LoraDelta, norm::RmsNorm,
};

const ERR_INPUT_DIM_MISMATCH: &str = "MLA input dimension mismatch";
const ERR_OUTPUT_DIM_MISMATCH: &str = "MLA output dimension mismatch";
const ERR_INVALID_MLA_ROPE_DIM: &str =
    "MLA kv_a_proj_with_mqa out_features must exceed kv_a_layernorm dim";
const ERR_INVALID_MLA_HEADS: &str =
    "MLA num_heads cannot be deduced from projection shapes or is zero";
const ERR_INVALID_MLA_QK_DIM: &str =
    "MLA qk_head_dim must exceed qk_rope_head_dim and divide q_b_proj out_features";
const ERR_INVALID_MLA_V_DIM: &str = "MLA v_head_dim must be non-zero and divide dense in_features";
const ERR_INVALID_MLA_ROPE_THETA: &str = "MLA rope_theta must be finite and greater than 1";
const ERR_MLA_CACHE_VIEW: &str = "MLA CPU attention requires host data for every cached token";

/// Projection and normalization components belonging to an MLA Attention block.
#[derive(Debug, Clone)]
pub struct MlaProjections {
    /// Query down-projection ($1536 \to 256$).
    pub q_a_proj: QuantLinear,
    /// Query rank `RMSNorm` ($256$).
    pub q_a_layernorm: RmsNorm,
    /// Query up-projection ($256 \to 3072$).
    pub q_b_proj: QuantLinear,
    /// Key-Value down-projection ($1536 \to 576$).
    pub kv_a_proj_with_mqa: QuantLinear,
    /// Key-Value latent `RMSNorm` ($512$).
    pub kv_a_layernorm: RmsNorm,
    /// Key-Value up-projection ($512 \to 4096$).
    pub kv_b_proj: QuantLinear,
    /// Optional head-wise output gate projection ($1536 \to 16$; absent in `DeepSeek`).
    pub g_proj: Option<QuantLinear>,
    /// Output projection ($2048 \to 1536$).
    pub dense: QuantLinear,
}

#[derive(Debug, Clone)]
struct MlaRopeConfig {
    inv_freqs: Vec<f32>,
    attention_scaling: f32,
    style: flm_common::RopeStyle,
    uses_custom_table: bool,
    device_inv_freqs: crate::modules::gqa::rope_cache::DeviceInvFreqs,
}

/// Multi-Head Latent Attention module.
#[derive(Debug, Clone)]
pub struct MlaAttention {
    /// Hidden dimension ($1536$).
    pub hidden_size: usize,
    /// Number of attention query heads ($16$).
    pub num_heads: usize,
    /// Query/key head dimension ($192$).
    pub qk_head_dim: usize,
    /// Non-rotary head dimension ($128$).
    pub qk_nope_head_dim: usize,
    /// Rotary head dimension ($64$).
    pub qk_rope_head_dim: usize,
    /// Value head dimension ($128$).
    pub v_head_dim: usize,
    /// Softmax scale factor ($192^{-0.5}$).
    pub scale: f32,
    /// `RoPE` base frequency $\theta$ of the rotary query/key lanes (model `rope_theta`).
    pub rope_theta: f64,
    /// Heap-boxed rotary frequency table, pairing style, and per-device upload cache.
    rope_cfg: Box<MlaRopeConfig>,

    /// Query down-projection ($1536 \to 256$).
    pub q_a_proj: QuantLinear,
    /// Query rank `RMSNorm` ($256$).
    pub q_a_layernorm: RmsNorm,
    /// Query up-projection ($256 \to 3072$).
    pub q_b_proj: QuantLinear,

    /// Key-Value down-projection ($1536 \to 576$).
    pub kv_a_proj_with_mqa: QuantLinear,
    /// Key-Value latent `RMSNorm` ($512$).
    pub kv_a_layernorm: RmsNorm,
    /// Key-Value up-projection ($512 \to 4096$).
    pub kv_b_proj: QuantLinear,

    /// Optional head-wise output gate projection ($1536 \to 16$; absent in `DeepSeek`).
    pub g_proj: Option<QuantLinear>,
    /// Output projection ($2048 \to 1536$).
    pub dense: QuantLinear,

    /// Optional `LoRA` adapter on `q_b_proj`.
    pub q_b_lora: Option<LoraDelta>,
    /// Optional `LoRA` adapter on `kv_b_proj`.
    pub kv_b_lora: Option<LoraDelta>,
    /// Optional `LoRA` adapter on `g_proj`.
    pub g_lora: Option<LoraDelta>,
    /// Optional `LoRA` adapter on `dense`.
    pub dense_lora: Option<LoraDelta>,
    /// Optional `DeepSeek-V3.2` / `V4` Dynamic Sparse Attention (`DSA`) Lightning Indexer (`L137.C.2`).
    pub dsa_indexer: Option<DsaLightningIndexer>,
    /// Per-device stable scratch cache for high-occupancy (`64` tok/split) Split-K MLA decode (`L188.E`).
    pub(crate) splitk_scratch: record::DeviceMlaSplitKScratch,
    /// Per-device cache of compact low-rank `kv_b_lora` GPU factors for Q4 additive absorption (`L188.E`).
    pub(crate) kv_b_lora_cache: record::DeviceMlaKvBLoraCache,
}

impl MlaAttention {
    /// Create a new MLA module from an explicit [`MlaSpec`] and the model's `RoPE` base `rope_theta`.
    ///
    /// # Panics
    /// Panics if `rope_theta` is not finite or not greater than 1 (use [`Self::new`] for a
    /// fallible constructor over untrusted checkpoint configuration).
    #[must_use]
    pub fn from_spec(p: MlaProjections, spec: &MlaSpec, rope_theta: f64) -> Self {
        let qk_head_dim = spec.qk_nope_head_dim + spec.qk_rope_head_dim;
        let scale = crate::modules::bindings::dim_to_f32_checked(qk_head_dim).powf(-0.5);
        let rope_inv_freqs = mla_rope_inv_freqs(spec.qk_rope_head_dim, rope_theta);

        Self {
            hidden_size: p.q_a_proj.in_features,
            num_heads: spec.num_heads.get(),
            qk_head_dim,
            qk_nope_head_dim: spec.qk_nope_head_dim,
            qk_rope_head_dim: spec.qk_rope_head_dim,
            v_head_dim: spec.v_head_dim,
            scale,
            rope_theta,
            rope_cfg: Box::new(MlaRopeConfig {
                inv_freqs: rope_inv_freqs,
                attention_scaling: 1.0,
                style: flm_common::RopeStyle::Interleaved,
                uses_custom_table: false,
                device_inv_freqs: crate::modules::gqa::rope_cache::DeviceInvFreqs::default(),
            }),
            q_a_proj: p.q_a_proj,
            q_a_layernorm: p.q_a_layernorm,
            q_b_proj: p.q_b_proj,
            kv_a_proj_with_mqa: p.kv_a_proj_with_mqa,
            kv_a_layernorm: p.kv_a_layernorm,
            kv_b_proj: p.kv_b_proj,
            g_proj: p.g_proj,
            dense: p.dense,
            q_b_lora: None,
            kv_b_lora: None,
            g_lora: None,
            dense_lora: None,
            dsa_indexer: None,
            splitk_scratch: record::DeviceMlaSplitKScratch::default(),
            kv_b_lora_cache: record::DeviceMlaKvBLoraCache::default(),
        }
    }

    /// Create a zero-initialized MLA module for testing and fallback scaffolding.
    ///
    /// # Panics
    /// Panics if `rope_theta` is not finite or not greater than 1.
    #[must_use]
    pub fn zeros(hidden_size: usize, rope_theta: f64) -> Self {
        use crate::constants::{
            MLA_KV_LORA_RANK, MLA_LATENT_CACHE_DIM, MLA_Q_LORA_RANK, MLA_QK_HEAD_DIM,
            MLA_QK_NOPE_HEAD_DIM, MLA_V_HEAD_DIM, NUM_ATTENTION_HEADS, QUANT_GROUP_SIZE,
        };
        Self::from_spec(
            MlaProjections {
                q_a_proj: QuantLinear::zeros_with_group_size(
                    hidden_size,
                    MLA_Q_LORA_RANK,
                    QUANT_GROUP_SIZE,
                ),
                q_a_layernorm: RmsNorm::unity(MLA_Q_LORA_RANK),
                q_b_proj: QuantLinear::zeros_with_group_size(
                    MLA_Q_LORA_RANK,
                    NUM_ATTENTION_HEADS * MLA_QK_HEAD_DIM,
                    QUANT_GROUP_SIZE,
                ),
                kv_a_proj_with_mqa: QuantLinear::zeros_with_group_size(
                    hidden_size,
                    MLA_LATENT_CACHE_DIM,
                    QUANT_GROUP_SIZE,
                ),
                kv_a_layernorm: RmsNorm::unity(MLA_KV_LORA_RANK),
                kv_b_proj: QuantLinear::zeros_with_group_size(
                    MLA_KV_LORA_RANK,
                    NUM_ATTENTION_HEADS * (MLA_QK_NOPE_HEAD_DIM + MLA_V_HEAD_DIM),
                    QUANT_GROUP_SIZE,
                ),
                g_proj: Some(QuantLinear::zeros_with_group_size(
                    hidden_size,
                    NUM_ATTENTION_HEADS,
                    QUANT_GROUP_SIZE,
                )),
                dense: QuantLinear::zeros_with_group_size(
                    NUM_ATTENTION_HEADS * MLA_V_HEAD_DIM,
                    hidden_size,
                    QUANT_GROUP_SIZE,
                ),
            },
            &MlaSpec {
                q_lora_rank: MLA_Q_LORA_RANK,
                kv_lora_rank: MLA_KV_LORA_RANK,
                qk_nope_head_dim: MLA_QK_NOPE_HEAD_DIM,
                qk_rope_head_dim: MLA_LATENT_CACHE_DIM - MLA_KV_LORA_RANK,
                v_head_dim: MLA_V_HEAD_DIM,
                num_heads: flm_common::HeadCount(NUM_ATTENTION_HEADS),
            },
            rope_theta,
        )
    }

    /// Create a new MLA module, dynamically deducing head counts and dimensions from projection
    /// shapes, with the model's `RoPE` base `rope_theta`.
    ///
    /// # Errors
    /// Returns [`flm_common::Error::Config`] if any projection dimension is zero or inconsistent, or
    /// if `rope_theta` is not finite or not greater than 1.
    pub fn new(p: MlaProjections, rope_theta: f64) -> flm_common::Result<Self> {
        let qk_rope_head_dim = p
            .kv_a_proj_with_mqa
            .out_features
            .checked_sub(p.kv_a_layernorm.dim)
            .filter(|&d| d > 0)
            .ok_or_else(|| flm_common::Error::Config(ERR_INVALID_MLA_ROPE_DIM.to_owned()))?;
        let deduced_from_kv = p
            .q_b_proj
            .out_features
            .checked_add(p.dense.in_features)
            .and_then(|sum_qd| sum_qd.checked_sub(p.kv_b_proj.out_features))
            .filter(|&d| d > 0 && d.is_multiple_of(qk_rope_head_dim))
            .map(|d| d.div_euclid(qk_rope_head_dim));
        let num_heads = if let Some(heads) = deduced_from_kv {
            heads
        } else if let Some(g) = &p.g_proj {
            g.out_features
        } else {
            return Err(flm_common::Error::Config(ERR_INVALID_MLA_HEADS.to_owned()));
        };
        if num_heads == 0 {
            return Err(flm_common::Error::Config(ERR_INVALID_MLA_HEADS.to_owned()));
        }
        let qk_head_dim = p
            .q_b_proj
            .out_features
            .checked_div(num_heads)
            .filter(|&d| d > qk_rope_head_dim)
            .ok_or_else(|| flm_common::Error::Config(ERR_INVALID_MLA_QK_DIM.to_owned()))?;
        let v_head_dim = p
            .dense
            .in_features
            .checked_div(num_heads)
            .filter(|&d| d > 0)
            .ok_or_else(|| flm_common::Error::Config(ERR_INVALID_MLA_V_DIM.to_owned()))?;

        let scale = dim_to_f32(qk_head_dim)?.powf(-0.5);
        validate_mla_rope_theta(rope_theta)?;
        let rope_inv_freqs = mla_rope_inv_freqs(qk_rope_head_dim, rope_theta);

        Ok(Self {
            hidden_size: p.q_a_proj.in_features,
            num_heads,
            qk_head_dim,
            qk_nope_head_dim: qk_head_dim - qk_rope_head_dim,
            qk_rope_head_dim,
            v_head_dim,
            scale,
            rope_theta,
            rope_cfg: Box::new(MlaRopeConfig {
                inv_freqs: rope_inv_freqs,
                attention_scaling: 1.0,
                style: flm_common::RopeStyle::Interleaved,
                uses_custom_table: false,
                device_inv_freqs: crate::modules::gqa::rope_cache::DeviceInvFreqs::default(),
            }),
            q_a_proj: p.q_a_proj,
            q_a_layernorm: p.q_a_layernorm,
            q_b_proj: p.q_b_proj,
            kv_a_proj_with_mqa: p.kv_a_proj_with_mqa,
            kv_a_layernorm: p.kv_a_layernorm,
            kv_b_proj: p.kv_b_proj,
            g_proj: p.g_proj,
            dense: p.dense,
            q_b_lora: None,
            kv_b_lora: None,
            g_lora: None,
            dense_lora: None,
            dsa_indexer: None,
            splitk_scratch: record::DeviceMlaSplitKScratch::default(),
            kv_b_lora_cache: record::DeviceMlaKvBLoraCache::default(),
        })
    }

    /// Override the attention softmax scale (e.g. `YaRN` `m^2 * qk_head_dim^-0.5` on `GigaChat4`).
    #[must_use]
    pub const fn with_scale(mut self, scale: f32) -> Self {
        self.scale = scale;
        self
    }

    /// Configure custom `RoPE` scaling / pairing style from [`flm_common::RopeSpec`].
    #[must_use]
    pub fn with_rope_spec(mut self, rope: &flm_common::RopeSpec) -> Self {
        let attention_scaling = flm_ops::kernels::rope::rope_attention_scaling(&rope.scaling);
        let uses_custom_table = !matches!(rope.scaling, flm_common::RopeScaling::None)
            || rope.style != flm_common::RopeStyle::Interleaved
            || (attention_scaling - 1.0_f32).abs() > f32::EPSILON;
        self.rope_theta = rope.theta;
        self.rope_cfg = Box::new(MlaRopeConfig {
            inv_freqs: flm_ops::kernels::rope::compute_rope_inv_freq(
                self.qk_rope_head_dim,
                rope.theta,
                &rope.scaling,
            ),
            attention_scaling,
            style: rope.style,
            uses_custom_table,
            device_inv_freqs: crate::modules::gqa::rope_cache::DeviceInvFreqs::default(),
        });
        self
    }

    /// Returns `true` when this MLA layer uses a custom `RoPE` frequency table (`YaRN` / `Linear` / `Llama3`)
    /// or non-interleaved pairing.
    #[must_use]
    pub const fn uses_custom_rope_table(&self) -> bool {
        self.rope_cfg.uses_custom_table
    }

    /// Returns the rotary inverse frequency table for this MLA layer.
    #[must_use]
    pub fn rope_inv_freqs(&self) -> &[f32] {
        &self.rope_cfg.inv_freqs
    }

    /// Returns the `RoPE` `cos` / `sin` magnitude factor (`1.0` unless scaled).
    #[must_use]
    pub const fn rope_attention_scaling(&self) -> f32 {
        self.rope_cfg.attention_scaling
    }

    /// Returns the `RoPE` coordinate pairing style for this MLA layer.
    #[must_use]
    pub const fn rope_style(&self) -> flm_common::RopeStyle {
        self.rope_cfg.style
    }

    /// Returns the per-device `RoPE` inverse frequency upload cache.
    pub(crate) const fn device_inv_freqs(
        &self,
    ) -> &crate::modules::gqa::rope_cache::DeviceInvFreqs {
        &self.rope_cfg.device_inv_freqs
    }

    /// Returns `true` when `g_proj` outputs an elementwise gate (`num_heads * v_head_dim`)
    /// rather than a per-head scalar gate (`num_heads`).
    #[must_use]
    pub fn has_elementwise_gate(&self) -> bool {
        self.g_proj
            .as_ref()
            .is_some_and(|g| g.out_features == self.num_heads.saturating_mul(self.v_head_dim))
    }

    /// Returns `true` if this MLA module matches standard DeepSeek/Bailing GPU decode dimensions.
    #[must_use]
    pub const fn is_standard_dims(&self) -> bool {
        self.num_heads == flm_ops::kernels::mla::MLA_NUM_HEADS
            && self.qk_head_dim == flm_ops::kernels::mla::MLA_QK_HEAD_DIM
            && self.qk_nope_head_dim == flm_ops::kernels::mla::MLA_QK_NOPE_DIM
            && self.qk_rope_head_dim == flm_ops::kernels::mla::MLA_QK_ROPE_DIM
            && self.v_head_dim == flm_ops::kernels::mla::MLA_V_HEAD_DIM
            && self.kv_a_layernorm.dim == flm_ops::kernels::mla::MLA_KV_LORA_RANK
    }

    /// Returns `true` if any MLA projection has an active `LoRA` delta adapter.
    #[must_use]
    pub const fn has_active_lora(&self) -> bool {
        self.q_b_lora.is_some()
            || self.kv_b_lora.is_some()
            || self.g_lora.is_some()
            || self.dense_lora.is_some()
    }

    /// Forward-pass rotary geometry of the cached `k_pe` keys (interleaved pairs over all
    /// `qk_rope_head_dim` lanes with this layer's `rope_theta`).
    #[must_use]
    pub fn key_rope(&self) -> KeyRope<'_> {
        KeyRope {
            inv_freqs: self.rope_inv_freqs(),
            layout: flm_ops::kernels::rope::RopeLayout::Interleaved,
        }
    }

    /// Width of one cached token of this layer (`kv_lora_rank` latent + `qk_rope_head_dim` key).
    #[must_use]
    pub const fn token_dims(&self) -> MlaTokenDims {
        MlaTokenDims {
            latent: self.kv_a_layernorm.dim,
            rope: self.qk_rope_head_dim,
        }
    }

    /// Unpacked host views of every cached token (sealed `CoW` pages included); packed
    /// `Bf16` / `Fp8E4m3` caches are unpacked into `scratch` (`L149.A.3`).
    ///
    /// # Panics
    /// Panics if a cached token has no host data or a mismatched width: attending over it would
    /// silently contribute zero scores / latents.
    fn cache_views<'c>(
        &self,
        cache: &'c MlaKvCache,
        scratch: &'c mut Vec<MlaKvEntry>,
    ) -> Vec<MlaTokenView<'c>> {
        let views = cache.token_views(self.token_dims(), scratch);
        assert!(
            views.is_ok(),
            "{ERR_MLA_CACHE_VIEW}: {:?}",
            views.as_ref().err()
        );
        views.unwrap_or_else(|_err| Vec::new())
    }

    #[inline]
    fn usize_to_f64_saturated(val: usize) -> f64 {
        match u32::try_from(val) {
            Ok(v) => f64::from(v),
            Err(err) => {
                tracing::debug!(error = %err, val, "MLA RoPE index exceeded u32::MAX; saturating");
                f64::from(u32::MAX)
            }
        }
    }

    #[inline]
    fn fill_rope_cos_sin(&self, pos: usize, cos_sin: &mut [(f32, f32)]) {
        let pos_f64 = Self::usize_to_f64_saturated(pos);
        let scale = self.rope_cfg.attention_scaling;
        for (slot, &freq) in cos_sin.iter_mut().zip(&self.rope_cfg.inv_freqs) {
            let angle = pos_f64 * f64::from(freq);
            let (sin_val, cos_val) = angle.sin_cos();
            let cos_f32 = flm_common::sampling::f64_to_f32_lossy(cos_val, 0.0_f32) * scale;
            let sin_f32 = flm_common::sampling::f64_to_f32_lossy(sin_val, 0.0_f32) * scale;
            *slot = (cos_f32, sin_f32);
        }
    }

    #[inline]
    fn apply_rope_with_cos_sin_style(
        style: flm_common::RopeStyle,
        vec: &mut [f32],
        cos_sin: &[(f32, f32)],
    ) {
        match style {
            flm_common::RopeStyle::Interleaved => {
                for ([v_even, v_odd], &(cos, sin)) in
                    vec.as_chunks_mut::<2>().0.iter_mut().zip(cos_sin)
                {
                    let old_even = *v_even;
                    let old_odd = *v_odd;
                    *v_even = old_even * cos - old_odd * sin;
                    *v_odd = old_even * sin + old_odd * cos;
                }
            }
            flm_common::RopeStyle::Neox => {
                let half = cos_sin.len();
                if let Some((first, second)) = vec.split_at_mut_checked(half) {
                    for ((a, b), &(cos, sin)) in first.iter_mut().zip(second).zip(cos_sin) {
                        let old_a = *a;
                        let old_b = *b;
                        *a = old_a * cos - old_b * sin;
                        *b = old_a * sin + old_b * cos;
                    }
                }
            }
        }
    }

    #[inline]
    fn apply_rope_with_cos_sin(vec: &mut [f32], cos_sin: &[(f32, f32)]) {
        Self::apply_rope_with_cos_sin_style(flm_common::RopeStyle::Interleaved, vec, cos_sin);
    }

    #[inline]
    pub(super) fn apply_output_gate_cpu(&self, gate_logits: &[f32], attn_out: &mut [f32]) {
        if gate_logits.len() == attn_out.len() {
            for (v, &g_logit) in attn_out.iter_mut().zip(gate_logits) {
                let g = 1.0_f32 / (1.0_f32 + (-g_logit).exp());
                *v *= g;
            }
        } else {
            for (&g_logit, out_slice) in gate_logits
                .iter()
                .zip(attn_out.chunks_exact_mut(self.v_head_dim))
            {
                let g = 1.0_f32 / (1.0_f32 + (-g_logit).exp());
                for v in out_slice {
                    *v *= g;
                }
            }
        }
    }

    fn compute_q_into(&self, x: &[f32], rope_cos_sin: &[(f32, f32)], q_out: &mut [f32]) {
        const MAX_MLA_Q_LATENT_STACK: usize = 2048;
        let q_lat_dim = self.q_a_layernorm.dim;
        let mut q_latent_stack = [0.0f32; MAX_MLA_Q_LATENT_STACK];
        let mut q_latent_heap: Vec<f32>;
        let q_latent: &mut [f32] = if let Some(s) = q_latent_stack.get_mut(..q_lat_dim) {
            s
        } else {
            q_latent_heap = vec![0.0f32; q_lat_dim];
            &mut q_latent_heap
        };

        self.q_a_proj.forward(x, q_latent);
        self.q_a_layernorm.forward_inplace(q_latent);

        self.q_b_proj.forward(q_latent, q_out);
        if let Some(ref lora) = self.q_b_lora {
            lora.apply(q_latent, q_out);
        }

        for head_chunk in q_out.chunks_exact_mut(self.qk_head_dim) {
            if let Some(rope_slice) = head_chunk.get_mut(self.qk_nope_head_dim..self.qk_head_dim) {
                Self::apply_rope_with_cos_sin_style(self.rope_style(), rope_slice, rope_cos_sin);
            }
        }
    }

    fn attend_into(&self, q: &[f32], cache: &MlaKvCache, attn_out: &mut [f32]) {
        let q_head_total = self.num_heads.saturating_mul(self.qk_head_dim);
        let query_count = q.len().checked_div(q_head_total).unwrap_or(1).max(1);
        let form = flm_common::MlaForm::from_query_count(query_count);
        match form {
            flm_common::MlaForm::Absorbed if self.kv_b_lora.is_none() => {
                self.attend_absorbed_into(q, cache, attn_out);
            }
            _ => self.attend_expanded_into(q, cache, attn_out),
        }
    }

    fn attend_absorbed_into(&self, q: &[f32], cache: &MlaKvCache, attn_out: &mut [f32]) {
        const MAX_MLA_KV_RANK_STACK: usize = 1024;
        const MAX_MLA_SCORES_STACK: usize = 4096;

        let mut unpacked = Vec::new();
        let views = self.cache_views(cache, &mut unpacked);
        let seq_len = views.len();
        attn_out.fill(0.0);
        let head_kv_stride = self.qk_nope_head_dim + self.v_head_dim;

        let mut scores_stack = [0.0f32; MAX_MLA_SCORES_STACK];
        let mut scores_heap: Vec<f32>;
        let scores: &mut [f32] = if let Some(s) = scores_stack.get_mut(..seq_len) {
            s
        } else {
            scores_heap = vec![0.0f32; seq_len];
            &mut scores_heap
        };

        let kv_rank = self.kv_a_layernorm.dim;
        let mut q_c_stack = [0.0f32; MAX_MLA_KV_RANK_STACK];
        let mut c_weighted_stack = [0.0f32; MAX_MLA_KV_RANK_STACK];
        let mut row_buf_stack = [0.0f32; MAX_MLA_KV_RANK_STACK];
        let mut q_c_heap: Vec<f32>;
        let mut c_weighted_heap: Vec<f32>;
        let mut row_buf_heap: Vec<f32>;

        let (q_c, c_weighted, row_buf): (&mut [f32], &mut [f32], &mut [f32]) =
            if let (Some(qc), Some(cw), Some(rb)) = (
                q_c_stack.get_mut(..kv_rank),
                c_weighted_stack.get_mut(..kv_rank),
                row_buf_stack.get_mut(..kv_rank),
            ) {
                (qc, cw, rb)
            } else {
                q_c_heap = vec![0.0f32; kv_rank];
                c_weighted_heap = vec![0.0f32; kv_rank];
                row_buf_heap = vec![0.0f32; kv_rank];
                (&mut q_c_heap, &mut c_weighted_heap, &mut row_buf_heap)
            };

        for (h, (q_head, out_slice)) in q
            .chunks_exact(self.qk_head_dim)
            .zip(attn_out.chunks_exact_mut(self.v_head_dim))
            .enumerate()
        {
            let (q_non_rotary, q_rope) = q_head.split_at(self.qk_nope_head_dim);
            let head_offset = h * head_kv_stride;

            // 1. Preproject query into latent space: q_c = q_non_rotary @ W_UK^(h)
            q_c.fill(0.0);
            for (i, &q_val) in q_non_rotary.iter().enumerate() {
                if q_val.abs() <= f32::EPSILON {
                    continue;
                }
                self.kv_b_proj.dequant_row(head_offset + i, row_buf);
                for (qc_elem, &w_elem) in q_c.iter_mut().zip(&*row_buf) {
                    *qc_elem += q_val * w_elem;
                }
            }

            // 2. Compute attention scores in latent + RoPE space
            for (t, entry) in views.iter().enumerate() {
                let dot_latent: f32 = q_c.iter().zip(entry.latent).map(|(a, b)| a * b).sum();
                let dot_rotary: f32 = q_rope.iter().zip(entry.k_pe).map(|(a, b)| a * b).sum();
                if let Some(score) = scores.get_mut(t) {
                    *score = (dot_latent + dot_rotary) * self.scale;
                }
            }

            // 3. Softmax over sequence length
            let max_score = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut sum_exp = 0.0f32;
            for s in &mut *scores {
                *s = (*s - max_score).exp();
                sum_exp += *s;
            }
            let inv_sum = 1.0 / (sum_exp + 1e-9);
            for s in &mut *scores {
                *s *= inv_sum;
            }

            // 4. Accumulate weighted latent state c_weighted = sum_t softmax_t * latent_t
            c_weighted.fill(0.0);
            for (t, &weight) in scores.iter().enumerate() {
                if let Some(entry) = views.get(t) {
                    for (cw_elem, &lat_elem) in c_weighted.iter_mut().zip(entry.latent) {
                        *cw_elem += weight * lat_elem;
                    }
                }
            }

            // 5. Output projection: out = W_UV^(h) @ c_weighted using direct 4-bit nibble QMV
            let v_offset = head_offset + self.qk_nope_head_dim;
            self.kv_b_proj
                .forward_row_range(v_offset, self.v_head_dim, c_weighted, out_slice);
        }
    }

    fn attend_expanded_into(&self, q: &[f32], cache: &MlaKvCache, attn_out: &mut [f32]) {
        let mut unpacked = Vec::new();
        let views = self.cache_views(cache, &mut unpacked);
        let seq_len = views.len();
        attn_out.fill(0.0);
        let head_kv_stride = self.qk_nope_head_dim + self.v_head_dim;

        let kv_b_dim = self.num_heads * head_kv_stride;
        let mut expanded_kvs = vec![0.0f32; seq_len * kv_b_dim];
        for (t, entry) in views.iter().enumerate() {
            let start = t * kv_b_dim;
            let end = start + kv_b_dim;
            if let Some(chunk) = expanded_kvs.get_mut(start..end) {
                self.kv_b_proj.forward(entry.latent, chunk);
                if let Some(ref lora) = self.kv_b_lora {
                    lora.apply(entry.latent, chunk);
                }
            }
        }

        let mut scores = vec![0.0f32; seq_len];

        for (h, (q_head, out_slice)) in q
            .chunks_exact(self.qk_head_dim)
            .zip(attn_out.chunks_exact_mut(self.v_head_dim))
            .enumerate()
        {
            let (q_non_rotary, q_rope) = q_head.split_at(self.qk_nope_head_dim);
            let head_offset = h * head_kv_stride;

            for (t, entry) in views.iter().enumerate() {
                let start = t * kv_b_dim + head_offset;
                let end = start + head_kv_stride;
                let Some(head_kv) = expanded_kvs.get(start..end) else {
                    continue;
                };
                let (k_non_rotary, _v) = head_kv.split_at(self.qk_nope_head_dim);
                let k_pe_t = entry.k_pe;

                let dot_non_rotary: f32 = q_non_rotary
                    .iter()
                    .zip(k_non_rotary)
                    .map(|(&a, &b)| a * b)
                    .sum();
                let dot_rotary: f32 = q_rope.iter().zip(k_pe_t).map(|(&a, &b)| a * b).sum();

                if let Some(score) = scores.get_mut(t) {
                    *score = (dot_non_rotary + dot_rotary) * self.scale;
                }
            }

            // Softmax over seq_len
            let max_score = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut sum_exp = 0.0f32;
            for s in &mut scores {
                *s = (*s - max_score).exp();
                sum_exp += *s;
            }
            let inv_sum = 1.0 / (sum_exp + 1e-9);
            for s in &mut scores {
                *s *= inv_sum;
            }

            // Weighted sum of values
            for (t, &weight) in scores.iter().enumerate() {
                let start = t * kv_b_dim + head_offset;
                let end = start + head_kv_stride;
                let Some(head_kv) = expanded_kvs.get(start..end) else {
                    continue;
                };
                let (_k_non_rotary, v) = head_kv.split_at(self.qk_nope_head_dim);

                for (out_elem, &v_elem) in out_slice.iter_mut().zip(v) {
                    *out_elem += weight * v_elem;
                }
            }
        }
    }

    /// Single-token decode forward pass against the compressed latent KV cache.
    ///
    /// # Panics
    /// Panics if `x.len != self.hidden_size` or `out.len != self.hidden_size`.
    pub fn forward(&self, x: &[f32], pos: usize, cache: &mut MlaKvCache, out: &mut [f32]) {
        const MAX_STACK_ROPE_PAIRS: usize = 64;
        const MAX_MLA_Q_OUT_STACK: usize = 4096;
        const MAX_MLA_COMPRESSED_STACK: usize = 1024;
        const MAX_MLA_ATTN_OUT_STACK: usize = 4096;
        const MAX_MLA_HEADS_STACK: usize = 64;

        assert_eq!(x.len(), self.hidden_size, "{ERR_INPUT_DIM_MISMATCH}");
        assert_eq!(out.len(), self.hidden_size, "{ERR_OUTPUT_DIM_MISMATCH}");

        // Precompute RoPE (cos, sin) pairs once for both Q heads and k_pe
        let rope_pairs = self.qk_rope_head_dim >> 1;
        let mut rope_stack = [(0.0f32, 0.0f32); MAX_STACK_ROPE_PAIRS];
        let mut rope_heap: Vec<(f32, f32)>;
        let rope_cos_sin: &mut [(f32, f32)] = if let Some(s) = rope_stack.get_mut(..rope_pairs) {
            s
        } else {
            rope_heap = vec![(0.0f32, 0.0f32); rope_pairs];
            &mut rope_heap
        };
        self.fill_rope_cos_sin(pos, rope_cos_sin);

        // 1. Query projection + RoPE
        let q_out_dim = self.num_heads * self.qk_head_dim;
        let mut q_stack = [0.0f32; MAX_MLA_Q_OUT_STACK];
        let mut q_heap: Vec<f32>;
        let q: &mut [f32] = if let Some(s) = q_stack.get_mut(..q_out_dim) {
            s
        } else {
            q_heap = vec![0.0f32; q_out_dim];
            &mut q_heap
        };
        self.compute_q_into(x, rope_cos_sin, q);

        // 2. KV down-projection into compressed latent + RoPE key
        let latent_cache_dim = self.kv_a_layernorm.dim + self.qk_rope_head_dim;
        let mut compressed_stack = [0.0f32; MAX_MLA_COMPRESSED_STACK];
        let mut compressed_heap: Vec<f32>;
        let compressed: &mut [f32] = if let Some(s) = compressed_stack.get_mut(..latent_cache_dim) {
            s
        } else {
            compressed_heap = vec![0.0f32; latent_cache_dim];
            &mut compressed_heap
        };
        self.kv_a_proj_with_mqa.forward(x, compressed);

        let (kv_latent, k_pe) = compressed.split_at_mut(self.kv_a_layernorm.dim);
        self.kv_a_layernorm.forward_inplace(kv_latent);
        Self::apply_rope_with_cos_sin_style(self.rope_style(), k_pe, rope_cos_sin);

        // Push new token into compressed latent KV cache
        cache.push(kv_latent, k_pe);

        // 3. Multi-head attention against cache history (or DSA Top-K sparse subset when active)
        let total_v_dim = self.num_heads * self.v_head_dim;
        let mut attn_out_stack = [0.0f32; MAX_MLA_ATTN_OUT_STACK];
        let mut attn_out_heap: Vec<f32>;
        let attn_out: &mut [f32] = if let Some(s) = attn_out_stack.get_mut(..total_v_dim) {
            s
        } else {
            attn_out_heap = vec![0.0f32; total_v_dim];
            &mut attn_out_heap
        };
        if let Some(ref indexer) = self.dsa_indexer
            && self.kv_b_lora.is_none()
        {
            let mut q_latent = vec![0.0_f32; self.q_a_layernorm.dim];
            self.q_a_proj.forward(x, &mut q_latent);
            self.q_a_layernorm.forward_inplace(&mut q_latent);
            let selected_positions = {
                let idx_cache = cache.indexer_cache.get_or_insert_with(|| {
                    IndexerKvCache::from_spec(indexer.spec, flm_common::KvPrecision::Fp8E4m3)
                });
                let (_scores, topk) =
                    indexer.step_and_select_positions(x, &q_latent, pos, idx_cache);
                topk
            };
            self.attend_sparse_absorbed_into(q, cache, &selected_positions, attn_out);
        } else {
            self.attend_into(q, cache, attn_out);
        }

        // 4. Optional output gate: out = out * sigmoid(g_proj(x)) (head-wise or element-wise)
        if let Some(ref g_proj) = self.g_proj {
            let gate_dim = g_proj.out_features;
            let mut gate_stack = [0.0f32; MAX_MLA_HEADS_STACK];
            let mut gate_heap: Vec<f32>;
            let gate_logits: &mut [f32] = if let Some(s) = gate_stack.get_mut(..gate_dim) {
                s
            } else {
                gate_heap = vec![0.0f32; gate_dim];
                &mut gate_heap
            };
            g_proj.forward(x, gate_logits);
            if let Some(ref lora) = self.g_lora {
                lora.apply(x, gate_logits);
            }
            self.apply_output_gate_cpu(gate_logits, attn_out);
        }

        // 5. Dense output projection
        self.dense.forward(attn_out, out);
        if let Some(ref lora) = self.dense_lora {
            lora.apply(attn_out, out);
        }
    }

    fn attend_batch_token(
        &self,
        q_tok: &[f32],
        cache: &MlaKvCache,
        (prior_expanded, prior_len): (&[f32], usize),
        expanded_kvs_batch: &[f32],
        seq_len: usize,
        attn_out_tok: &mut [f32],
    ) {
        let head_kv_stride = self.qk_nope_head_dim + self.v_head_dim;
        let kv_b_dim = self.num_heads * head_kv_stride;
        let mut unpacked = Vec::new();
        let views = self.cache_views(cache, &mut unpacked);
        let mut scores = vec![0.0f32; seq_len];

        for (h, (head_q, out_slice)) in q_tok
            .chunks_exact(self.qk_head_dim)
            .zip(attn_out_tok.chunks_exact_mut(self.v_head_dim))
            .enumerate()
        {
            let (nope_part, rotary_part) = head_q.split_at(self.qk_nope_head_dim);
            let head_offset = h * head_kv_stride;

            for t in 0..seq_len {
                let head_kv_opt = if t < prior_len {
                    let offset = t * kv_b_dim + head_offset;
                    prior_expanded.get(offset..offset + head_kv_stride)
                } else {
                    let cur_t = t - prior_len;
                    let offset = cur_t * kv_b_dim + head_offset;
                    expanded_kvs_batch.get(offset..offset + head_kv_stride)
                };
                let Some(head_kv) = head_kv_opt else {
                    continue;
                };
                let (k_nope, _v) = head_kv.split_at(self.qk_nope_head_dim);
                let Some(entry) = views.get(t) else {
                    continue;
                };

                let dot_nope: f32 = nope_part.iter().zip(k_nope).map(|(&a, &b)| a * b).sum();
                let dot_pe: f32 = rotary_part
                    .iter()
                    .zip(entry.k_pe)
                    .map(|(&a, &b)| a * b)
                    .sum();
                if let Some(s) = scores.get_mut(t) {
                    *s = (dot_nope + dot_pe) * self.scale;
                }
            }

            let max_score = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut sum_exp = 0.0f32;
            for s in &mut scores {
                *s = (*s - max_score).exp();
                sum_exp += *s;
            }
            let inv_sum = 1.0 / (sum_exp + 1e-9);
            for s in &mut scores {
                *s *= inv_sum;
            }

            out_slice.fill(0.0);
            for (t, &weight) in scores.iter().enumerate() {
                let head_kv_opt = if t < prior_len {
                    let offset = t * kv_b_dim + head_offset;
                    prior_expanded.get(offset..offset + head_kv_stride)
                } else {
                    let cur_t = t - prior_len;
                    let offset = cur_t * kv_b_dim + head_offset;
                    expanded_kvs_batch.get(offset..offset + head_kv_stride)
                };
                let Some(head_kv) = head_kv_opt else {
                    continue;
                };
                let (_k_nope, v) = head_kv.split_at(self.qk_nope_head_dim);
                for (out_elem, &v_elem) in out_slice.iter_mut().zip(v) {
                    *out_elem += weight * v_elem;
                }
            }
        }
    }

    /// Batched multi-token prefill forward pass executing `q_a_proj`, `q_a_layernorm`, `q_b_proj`,
    /// `kv_a_proj_with_mqa`, `g_proj`, and `dense` as `[num_tokens, dim]` batched matrix
    /// multiplications (`qmm`), stepping only causal KV cache insertion and attention across `0..num_tokens`.
    ///
    /// # Panics
    /// Panics if `x_batch.len != num_tokens * self.hidden_size` or `out_batch.len != num_tokens * self.hidden_size`.
    pub fn forward_batch(
        &self,
        x_batch: &[f32],
        num_tokens: usize,
        cache: &mut MlaKvCache,
        out_batch: &mut [f32],
    ) {
        assert_eq!(
            x_batch.len(),
            num_tokens.saturating_mul(self.hidden_size),
            "{ERR_INPUT_DIM_MISMATCH}"
        );
        assert_eq!(
            out_batch.len(),
            num_tokens.saturating_mul(self.hidden_size),
            "{ERR_OUTPUT_DIM_MISMATCH}"
        );
        if num_tokens == 0 {
            return;
        }
        if num_tokens == 1 {
            let pos = cache.len();
            self.forward(x_batch, pos, cache, out_batch);
            return;
        }

        let q_rank = self.q_a_layernorm.dim;
        let q_out_dim = self.num_heads * self.qk_head_dim;
        let latent_cache_dim = self.kv_a_layernorm.dim + self.qk_rope_head_dim;
        let total_v_dim = self.num_heads * self.v_head_dim;

        let mut q_a_batch = vec![0.0f32; num_tokens * q_rank];
        self.q_a_proj
            .forward_batch(x_batch, num_tokens, &mut q_a_batch);
        self.q_a_layernorm
            .forward_batch_inplace(&mut q_a_batch, num_tokens);

        let mut q_batch = vec![0.0f32; num_tokens * q_out_dim];
        self.q_b_proj
            .forward_batch(&q_a_batch, num_tokens, &mut q_batch);
        if let Some(ref lora) = self.q_b_lora {
            for (qa_tok, q_tok) in q_a_batch
                .chunks_exact(q_rank)
                .zip(q_batch.chunks_exact_mut(q_out_dim))
            {
                lora.apply(qa_tok, q_tok);
            }
        }

        let mut compressed_batch = vec![0.0f32; num_tokens * latent_cache_dim];
        self.kv_a_proj_with_mqa
            .forward_batch(x_batch, num_tokens, &mut compressed_batch);

        let kv_rank = self.kv_a_layernorm.dim;
        let mut kv_latents_batch = vec![0.0f32; num_tokens * kv_rank];
        for (comp_tok, kv_lat) in compressed_batch
            .chunks_exact_mut(latent_cache_dim)
            .zip(kv_latents_batch.chunks_exact_mut(kv_rank))
        {
            let (lat, _) = comp_tok.split_at_mut(kv_rank);
            self.kv_a_layernorm.forward_inplace(lat);
            kv_lat.copy_from_slice(lat);
        }

        let head_kv_stride = self.qk_nope_head_dim + self.v_head_dim;
        let kv_b_dim = self.num_heads * head_kv_stride;
        let prior_len = cache.len();
        let use_absorbed_batch =
            self.kv_b_lora.is_none() && num_tokens < flm_common::MLA_CROSSOVER_QUERY_COUNT;

        let (expanded_kvs_batch, prior_expanded) = if use_absorbed_batch {
            (Vec::new(), Vec::new())
        } else {
            let mut expanded_kvs = vec![0.0f32; num_tokens * kv_b_dim];
            self.kv_b_proj
                .forward_batch(&kv_latents_batch, num_tokens, &mut expanded_kvs);
            if let Some(ref lora) = self.kv_b_lora {
                for (lat_tok, exp_tok) in kv_latents_batch
                    .chunks_exact(kv_rank)
                    .zip(expanded_kvs.chunks_exact_mut(kv_b_dim))
                {
                    lora.apply(lat_tok, exp_tok);
                }
            }

            let mut prior_exp = vec![0.0f32; prior_len * kv_b_dim];
            if prior_len > 0 {
                let mut prior_latents = vec![0.0f32; prior_len * kv_rank];
                let mut unpacked = Vec::new();
                for (entry, p_lat) in self
                    .cache_views(cache, &mut unpacked)
                    .iter()
                    .zip(prior_latents.chunks_exact_mut(kv_rank))
                {
                    p_lat.copy_from_slice(entry.latent);
                }
                self.kv_b_proj
                    .forward_batch(&prior_latents, prior_len, &mut prior_exp);
                if let Some(ref lora) = self.kv_b_lora {
                    for (lat_tok, exp_tok) in prior_latents
                        .chunks_exact(kv_rank)
                        .zip(prior_exp.chunks_exact_mut(kv_b_dim))
                    {
                        lora.apply(lat_tok, exp_tok);
                    }
                }
            }
            (expanded_kvs, prior_exp)
        };

        let gate_dim = self.g_proj.as_ref().map_or(0, |g| g.out_features);
        let mut gate_batch = if let Some(ref g_proj) = self.g_proj {
            let mut gb = vec![0.0f32; num_tokens * gate_dim];
            g_proj.forward_batch(x_batch, num_tokens, &mut gb);
            if let Some(ref lora) = self.g_lora {
                for (x_tok, g_tok) in x_batch
                    .chunks_exact(self.hidden_size)
                    .zip(gb.chunks_exact_mut(gate_dim))
                {
                    lora.apply(x_tok, g_tok);
                }
            }
            Some(gb)
        } else {
            None
        };

        let rope_pairs = self.qk_rope_head_dim >> 1;
        let mut rope_cos_sin = vec![(0.0f32, 0.0f32); rope_pairs];
        let mut attn_out_batch = vec![0.0f32; num_tokens * total_v_dim];

        for tok_idx in 0..num_tokens {
            let pos = cache.len();
            self.fill_rope_cos_sin(pos, &mut rope_cos_sin);

            let Some(q_tok) = q_batch.get_mut(tok_idx * q_out_dim..(tok_idx + 1) * q_out_dim)
            else {
                continue;
            };
            for head_q in q_tok.chunks_exact_mut(self.qk_head_dim) {
                let (_q_nope, q_rope) = head_q.split_at_mut(self.qk_nope_head_dim);
                Self::apply_rope_with_cos_sin_style(self.rope_style(), q_rope, &rope_cos_sin);
            }

            let Some(comp_tok) = compressed_batch
                .get_mut(tok_idx * latent_cache_dim..(tok_idx + 1) * latent_cache_dim)
            else {
                continue;
            };
            let (kv_latent, k_pe) = comp_tok.split_at_mut(self.kv_a_layernorm.dim);
            Self::apply_rope_with_cos_sin_style(self.rope_style(), k_pe, &rope_cos_sin);
            cache.push(kv_latent, k_pe);

            let Some(attn_out_tok) =
                attn_out_batch.get_mut(tok_idx * total_v_dim..(tok_idx + 1) * total_v_dim)
            else {
                continue;
            };

            if let Some(ref indexer) = self.dsa_indexer
                && self.kv_b_lora.is_none()
                && let (Some(x_tok), Some(q_lat_tok)) = (
                    x_batch.get(tok_idx * self.hidden_size..(tok_idx + 1) * self.hidden_size),
                    q_a_batch.get(tok_idx * q_rank..(tok_idx + 1) * q_rank),
                )
            {
                let selected_positions = {
                    let idx_cache = cache.indexer_cache.get_or_insert_with(|| {
                        IndexerKvCache::from_spec(indexer.spec, flm_common::KvPrecision::Fp8E4m3)
                    });
                    let (_scores, topk) =
                        indexer.step_and_select_positions(x_tok, q_lat_tok, pos, idx_cache);
                    topk
                };
                self.attend_sparse_absorbed_into(q_tok, cache, &selected_positions, attn_out_tok);
            } else if use_absorbed_batch {
                self.attend_absorbed_into(q_tok, cache, attn_out_tok);
            } else {
                let seq_len = prior_len + tok_idx + 1;
                self.attend_batch_token(
                    q_tok,
                    cache,
                    (&prior_expanded, prior_len),
                    &expanded_kvs_batch,
                    seq_len,
                    attn_out_tok,
                );
            }

            if let Some(ref mut gb) = gate_batch
                && let Some(gate_logits) = gb.get(tok_idx * gate_dim..(tok_idx + 1) * gate_dim)
            {
                self.apply_output_gate_cpu(gate_logits, attn_out_tok);
            }
        }

        self.dense
            .forward_batch(&attn_out_batch, num_tokens, out_batch);
        if let Some(ref lora) = self.dense_lora {
            for (attn_tok, out_tok) in attn_out_batch
                .chunks_exact(total_v_dim)
                .zip(out_batch.chunks_exact_mut(self.hidden_size))
            {
                lora.apply(attn_tok, out_tok);
            }
        }
    }
}

/// Whether `rope_theta` is a usable `RoPE` base (finite and greater than 1).
fn is_valid_mla_rope_theta(rope_theta: f64) -> bool {
    rope_theta.is_finite() && rope_theta > 1.0
}

/// Reject a `RoPE` base that would produce non-finite or non-decaying rotary frequencies.
fn validate_mla_rope_theta(rope_theta: f64) -> flm_common::Result<()> {
    if is_valid_mla_rope_theta(rope_theta) {
        Ok(())
    } else {
        Err(flm_common::Error::Config(format!(
            "{ERR_INVALID_MLA_ROPE_THETA}: {rope_theta}"
        )))
    }
}

/// Rotary inverse frequencies of an MLA layer's `qk_rope_head_dim` lanes for base `rope_theta`.
///
/// # Panics
/// Panics if `rope_theta` is not finite or not greater than 1.
fn mla_rope_inv_freqs(qk_rope_head_dim: usize, rope_theta: f64) -> Vec<f32> {
    assert!(
        is_valid_mla_rope_theta(rope_theta),
        "{ERR_INVALID_MLA_ROPE_THETA}: {rope_theta}"
    );
    flm_ops::kernels::rope::compute_inv_freq_standard(qk_rope_head_dim, rope_theta)
}
