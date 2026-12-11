//! Neural Multi-Token Prediction (`MtpModule`) loading and executing `nextn.*` / `mtp.*`
//! checkpoint weights (`eh_proj`, `enorm`, `hnorm`, 1-layer MTP decoder block, `shared_head_norm`) (`L110.J.1`).

use std::collections::HashMap;

use crate::modules::{linear::Linear, norm::RmsNorm};

pub mod native;
pub use native::{
    DEFAULT_MTP_DRAFT_VOCAB, DRAFT_VOCAB_CONTROL_TAIL_IDS, DRAFT_VOCAB_DISABLE_MISS_RATE,
    DRAFT_VOCAB_EMA_ALPHA, DRAFT_VOCAB_REENABLE_MISS_RATE, MtpFlavor, NativeMtpModule,
    NativeMtpScratch, NativeMtpState, forward_quant_linear_prefix_rows, update_draft_vocab_ema,
};

const DEFAULT_RMS_EPS: f32 = 1e-6;
const DEFAULT_NUM_HEADS: usize = 4;
/// Default rotary position embedding base frequency ($\theta$) for [`MtpConfig`].
pub const DEFAULT_MTP_ROPE_THETA: f32 = 10_000.0;

/// Canonical checkpoint tensor names for a `nextn.*` or `mtp.*` Multi-Token Prediction module (`L110.J.1`, `L166.B.3`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MtpTensorNames {
    /// Embedding `RMSNorm` weight (`nextn.enorm.weight` or `mtp.pre_fc_norm_embedding.weight`).
    pub enorm: String,
    /// Trunk hidden-state `RMSNorm` weight (`nextn.hnorm.weight` or `mtp.pre_fc_norm_hidden.weight`).
    pub hnorm: String,
    /// Concatenated `[d_model, 2 * d_model]` fusion projection (`nextn.eh_proj.weight` or `mtp.fc.weight`).
    pub eh_proj: String,
    /// Pre-attention `RMSNorm` weight (`nextn.input_layernorm.weight` or `mtp.layers.0.input_layernorm.weight`).
    pub input_layernorm: String,
    /// Query projection weight (`nextn.self_attn.q_proj.weight` or `mtp.layers.0.self_attn.q_proj.weight`).
    pub q_proj: String,
    /// Key projection weight (`nextn.self_attn.k_proj.weight` or `mtp.layers.0.self_attn.k_proj.weight`).
    pub k_proj: String,
    /// Value projection weight (`nextn.self_attn.v_proj.weight` or `mtp.layers.0.self_attn.v_proj.weight`).
    pub v_proj: String,
    /// Attention output projection weight (`nextn.self_attn.o_proj.weight` or `mtp.layers.0.self_attn.o_proj.weight`).
    pub o_proj: String,
    /// Post-attention `RMSNorm` weight (`nextn.post_attention_layernorm.weight` or `mtp.layers.0.post_attention_layernorm.weight`).
    pub post_attention_layernorm: String,
    /// SwiGLU gate projection weight (`nextn.mlp.gate_proj.weight` or `mtp.layers.0.mlp.gate_proj.weight`).
    pub gate_proj: String,
    /// SwiGLU up projection weight (`nextn.mlp.up_proj.weight` or `mtp.layers.0.mlp.up_proj.weight`).
    pub up_proj: String,
    /// SwiGLU down projection weight (`nextn.mlp.down_proj.weight` or `mtp.layers.0.mlp.down_proj.weight`).
    pub down_proj: String,
    /// Output head `RMSNorm` weight (`nextn.shared_head.norm.weight` or `mtp.norm.weight`).
    pub shared_head_norm: String,
    /// Shared token embedding table (`nextn.embed_tokens.weight` or `model.embed_tokens.weight`).
    pub embed_tokens: String,
    /// Shared vocabulary output projection (`nextn.shared_head.head.weight` or `lm_head.weight`).
    pub lm_head: String,
}

const TENSOR_ALIAS_EMBED_TOKENS: &str = "model.embed_tokens.weight";
const TENSOR_ALIAS_LM_HEAD: &str = "lm_head.weight";
const TENSOR_SHARED_ALIASES: [&str; 2] = [TENSOR_ALIAS_EMBED_TOKENS, TENSOR_ALIAS_LM_HEAD];

impl MtpTensorNames {
    /// Return all 15 canonical checkpoint tensor names in deterministic load order.
    #[must_use]
    pub fn all_keys(&self) -> [&str; 15] {
        [
            &self.enorm,
            &self.hnorm,
            &self.eh_proj,
            &self.input_layernorm,
            &self.q_proj,
            &self.k_proj,
            &self.v_proj,
            &self.o_proj,
            &self.post_attention_layernorm,
            &self.gate_proj,
            &self.up_proj,
            &self.down_proj,
            &self.shared_head_norm,
            &self.embed_tokens,
            &self.lm_head,
        ]
    }

    /// Construct tensor names for `BailingMoeV2` / `DeepSeek-V3` `model.layers.<N>.nextn.*` layout.
    #[must_use]
    pub fn for_nextn_layer(layer_idx: usize) -> Self {
        let prefix = format!("model.layers.{layer_idx}.nextn");
        Self {
            enorm: format!("{prefix}.enorm.weight"),
            hnorm: format!("{prefix}.hnorm.weight"),
            eh_proj: format!("{prefix}.eh_proj.weight"),
            input_layernorm: format!("{prefix}.input_layernorm.weight"),
            q_proj: format!("{prefix}.self_attn.q_proj.weight"),
            k_proj: format!("{prefix}.self_attn.k_proj.weight"),
            v_proj: format!("{prefix}.self_attn.v_proj.weight"),
            o_proj: format!("{prefix}.self_attn.o_proj.weight"),
            post_attention_layernorm: format!("{prefix}.post_attention_layernorm.weight"),
            gate_proj: format!("{prefix}.mlp.gate_proj.weight"),
            up_proj: format!("{prefix}.mlp.up_proj.weight"),
            down_proj: format!("{prefix}.mlp.down_proj.weight"),
            shared_head_norm: format!("{prefix}.shared_head.norm.weight"),
            embed_tokens: format!("{prefix}.embed_tokens.weight"),
            lm_head: format!("{prefix}.shared_head.head.weight"),
        }
    }

    /// Construct tensor names for `Qwen3-Next` `mtp.*` layout.
    #[must_use]
    pub fn for_qwen_mtp() -> Self {
        Self {
            enorm: "mtp.pre_fc_norm_embedding.weight".to_owned(),
            hnorm: "mtp.pre_fc_norm_hidden.weight".to_owned(),
            eh_proj: "mtp.fc.weight".to_owned(),
            input_layernorm: "mtp.layers.0.input_layernorm.weight".to_owned(),
            q_proj: "mtp.layers.0.self_attn.q_proj.weight".to_owned(),
            k_proj: "mtp.layers.0.self_attn.k_proj.weight".to_owned(),
            v_proj: "mtp.layers.0.self_attn.v_proj.weight".to_owned(),
            o_proj: "mtp.layers.0.self_attn.o_proj.weight".to_owned(),
            post_attention_layernorm: "mtp.layers.0.post_attention_layernorm.weight".to_owned(),
            gate_proj: "mtp.layers.0.mlp.gate_proj.weight".to_owned(),
            up_proj: "mtp.layers.0.mlp.up_proj.weight".to_owned(),
            down_proj: "mtp.layers.0.mlp.down_proj.weight".to_owned(),
            shared_head_norm: "mtp.norm.weight".to_owned(),
            embed_tokens: "model.embed_tokens.weight".to_owned(),
            lm_head: "lm_head.weight".to_owned(),
        }
    }
}

/// Configuration for [`MtpModule`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MtpConfig {
    /// Model hidden dimension ($d_{\text{model}}$).
    pub d_model: usize,
    /// Vocabulary size ($V$).
    pub vocab_size: usize,
    /// Number of attention heads in the 1-layer MTP decoder block.
    pub num_heads: usize,
    /// Feed-forward intermediate size in the 1-layer MTP decoder block.
    pub intermediate_size: usize,
    /// `RMSNorm` epsilon.
    pub rms_norm_eps: f32,
    /// Rotary position embedding base frequency ($\theta$).
    pub rope_theta: f32,
}

impl MtpConfig {
    /// Create a standard [`MtpConfig`] for `d_model` and `vocab_size`.
    #[must_use]
    pub const fn new(d_model: usize, vocab_size: usize) -> Self {
        let d = if d_model > 0 { d_model } else { 1 };
        let num_heads = if d >= DEFAULT_NUM_HEADS && d.is_multiple_of(DEFAULT_NUM_HEADS) {
            DEFAULT_NUM_HEADS
        } else {
            1
        };
        Self {
            d_model: d,
            vocab_size: if vocab_size > 0 { vocab_size } else { 1 },
            num_heads,
            intermediate_size: d * 2,
            rms_norm_eps: DEFAULT_RMS_EPS,
            rope_theta: DEFAULT_MTP_ROPE_THETA,
        }
    }

    /// Return a copy of this [`MtpConfig`] with a custom `rope_theta`.
    #[must_use]
    pub const fn with_rope_theta(mut self, rope_theta: f32) -> Self {
        self.rope_theta = if rope_theta > 0.0 {
            rope_theta
        } else {
            DEFAULT_MTP_ROPE_THETA
        };
        self
    }
}

/// Recurrent and causal KV cache state for [`MtpModule`], supporting $O(1)$ speculative rewind via [`Self::rollback`].
#[derive(Debug, Clone, Default)]
pub struct MtpState {
    /// Cached key vectors per MTP position (`[pos][d_model]`).
    pub k_cache: Vec<Vec<f32>>,
    /// Cached value vectors per MTP position (`[pos][d_model]`).
    pub v_cache: Vec<Vec<f32>>,
    /// Per-position MTP output hidden states (`[pos][d_model]`).
    pub hidden_history: Vec<Vec<f32>>,
}

impl MtpState {
    /// Create an empty [`MtpState`].
    #[must_use]
    pub const fn new() -> Self {
        Self {
            k_cache: Vec::new(),
            v_cache: Vec::new(),
            hidden_history: Vec::new(),
        }
    }

    /// Number of positions currently stored in the MTP state.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.k_cache.len()
    }

    /// Return `true` if the MTP state is empty.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.k_cache.is_empty()
    }

    /// Rewind the MTP KV cache and hidden state history by `rejected_tokens` positions (`L110.J.1`).
    pub fn rollback(&mut self, rejected_tokens: usize) {
        let target_len = self.k_cache.len().saturating_sub(rejected_tokens);
        self.k_cache.truncate(target_len);
        self.v_cache.truncate(target_len);
        self.hidden_history.truncate(target_len);
    }

    /// Truncate the MTP state to an exact `target_len`.
    pub fn truncate(&mut self, target_len: usize) {
        self.k_cache.truncate(target_len);
        self.v_cache.truncate(target_len);
        self.hidden_history.truncate(target_len);
    }

    /// Clear all cached positions.
    pub fn reset(&mut self) {
        self.k_cache.clear();
        self.v_cache.clear();
        self.hidden_history.clear();
    }
}

/// Neural Multi-Token Prediction module (`eh_proj`, `enorm`, `hnorm`, 1-layer decoder block, `shared_head_norm`) (`L110.J.1`).
#[derive(Debug, Clone)]
pub struct MtpModule {
    /// Configuration (`d_model`, `vocab_size`, `num_heads`, `intermediate_size`).
    pub config: MtpConfig,
    /// `RMSNorm` applied to `embed(y_t)` (`[d_model]`).
    pub enorm: RmsNorm,
    /// `RMSNorm` applied to trunk hidden state `h_t` (`[d_model]`).
    pub hnorm: RmsNorm,
    /// Fusion projection `eh_proj` (`[d_model, 2 * d_model]`).
    pub eh_proj: Linear,
    /// Pre-attention `RMSNorm` of the 1-layer MTP decoder block (`[d_model]`).
    pub input_layernorm: RmsNorm,
    /// Query projection of the 1-layer MTP decoder block (`[d_model, d_model]`).
    pub q_proj: Linear,
    /// Key projection of the 1-layer MTP decoder block (`[d_model, d_model]`).
    pub k_proj: Linear,
    /// Value projection of the 1-layer MTP decoder block (`[d_model, d_model]`).
    pub v_proj: Linear,
    /// Output projection of the 1-layer MTP decoder block (`[d_model, d_model]`).
    pub o_proj: Linear,
    /// Post-attention `RMSNorm` of the 1-layer MTP decoder block (`[d_model]`).
    pub post_attention_layernorm: RmsNorm,
    /// SwiGLU gate projection (`[intermediate_size, d_model]`).
    pub gate_proj: Linear,
    /// SwiGLU up projection (`[intermediate_size, d_model]`).
    pub up_proj: Linear,
    /// SwiGLU down projection (`[d_model, intermediate_size]`).
    pub down_proj: Linear,
    /// Final head `RMSNorm` before `lm_head` (`shared_head.norm` / `mtp.norm`, `[d_model]`).
    pub shared_head_norm: RmsNorm,
    /// Token embedding table (`[vocab_size, d_model]`).
    pub embed_tokens: Vec<f32>,
    /// Shared vocabulary output projection (`[vocab_size, d_model]`).
    pub lm_head: Linear,
}

fn seeded_vec(len: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut state = seed ^ 0x9E37_79B9_7F4A_7C15;
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        let [_, _, _, _, _, b5, b6, b7] = state.to_le_bytes();
        let raw24 = f32::from(u16::from_le_bytes([b6, b7])) * 256.0_f32 + f32::from(b5);
        let unit = (raw24 - 8_388_608.0_f32) / 8_388_608.0_f32;
        out.push(unit * scale);
    }
    out
}

fn apply_rotary_inplace(vec: &mut [f32], pos: usize, head_dim: usize, rope_theta: f32) {
    let pos_f32 = u16::try_from(pos).map_or_else(|_err| f32::from(u16::MAX), f32::from);
    let theta = if rope_theta > 0.0 {
        rope_theta
    } else {
        DEFAULT_MTP_ROPE_THETA
    };
    let effective_head_dim = head_dim.max(2);
    for head_slice in vec.chunks_mut(effective_head_dim) {
        let half_dim = u16::try_from(head_slice.len().div_euclid(2).max(1))
            .map_or_else(|_err| f32::from(u16::MAX), f32::from);
        for (pair_idx, [x0, x1]) in head_slice.as_chunks_mut::<2>().0.iter_mut().enumerate() {
            let pair_idx_f32 =
                u16::try_from(pair_idx).map_or_else(|_err| f32::from(u16::MAX), f32::from);
            let freq = 1.0_f32 / theta.powf(pair_idx_f32 / half_dim);
            let angle = pos_f32 * freq;
            let (sin_a, cos_a) = angle.sin_cos();
            let orig0 = *x0;
            let orig1 = *x1;
            *x0 = orig0 * cos_a - orig1 * sin_a;
            *x1 = orig0 * sin_a + orig1 * cos_a;
        }
    }
}

impl MtpModule {
    /// Construct a deterministically seeded [`MtpModule`] for `d_model` and `vocab_size` (`L110.J.1`).
    #[must_use]
    pub fn seeded(d_model: usize, vocab_size: usize, seed: u64) -> Self {
        Self::seeded_with_config(MtpConfig::new(d_model, vocab_size), seed)
    }

    /// Construct a deterministically seeded [`MtpModule`] using an explicit [`MtpConfig`].
    #[must_use]
    pub fn seeded_with_config(cfg: MtpConfig, seed: u64) -> Self {
        let d = cfg.d_model.max(1);
        let num_heads = if cfg.num_heads > 0 && d.is_multiple_of(cfg.num_heads) {
            cfg.num_heads
        } else if d >= DEFAULT_NUM_HEADS && d.is_multiple_of(DEFAULT_NUM_HEADS) {
            DEFAULT_NUM_HEADS
        } else {
            1
        };
        let cfg = MtpConfig {
            d_model: d,
            vocab_size: cfg.vocab_size.max(1),
            num_heads,
            intermediate_size: cfg.intermediate_size.max(1),
            rms_norm_eps: cfg.rms_norm_eps,
            rope_theta: if cfg.rope_theta > 0.0 {
                cfg.rope_theta
            } else {
                DEFAULT_MTP_ROPE_THETA
            },
        };
        let v = cfg.vocab_size;
        let inter = cfg.intermediate_size;
        let d_scale = crate::modules::dim_to_f32(d).unwrap_or(1.0).powf(-0.5);
        let inter_scale = crate::modules::dim_to_f32(inter).unwrap_or(1.0).powf(-0.5);

        Self {
            config: cfg,
            enorm: RmsNorm::new(
                d,
                cfg.rms_norm_eps,
                seeded_vec(d, seed.wrapping_add(1), 0.25)
                    .into_iter()
                    .map(|x| 1.0 + x)
                    .collect(),
            ),
            hnorm: RmsNorm::new(
                d,
                cfg.rms_norm_eps,
                seeded_vec(d, seed.wrapping_add(2), 0.25)
                    .into_iter()
                    .map(|x| 1.0 + x)
                    .collect(),
            ),
            eh_proj: Linear::new(
                2 * d,
                d,
                seeded_vec(d * (2 * d), seed.wrapping_add(3), d_scale),
                None,
            ),
            input_layernorm: RmsNorm::new(d, cfg.rms_norm_eps, vec![1.0; d]),
            q_proj: Linear::new(d, d, seeded_vec(d * d, seed.wrapping_add(4), d_scale), None),
            k_proj: Linear::new(d, d, seeded_vec(d * d, seed.wrapping_add(5), d_scale), None),
            v_proj: Linear::new(d, d, seeded_vec(d * d, seed.wrapping_add(6), d_scale), None),
            o_proj: Linear::new(d, d, seeded_vec(d * d, seed.wrapping_add(7), d_scale), None),
            post_attention_layernorm: RmsNorm::new(d, cfg.rms_norm_eps, vec![1.0; d]),
            gate_proj: Linear::new(
                d,
                inter,
                seeded_vec(inter * d, seed.wrapping_add(8), d_scale),
                None,
            ),
            up_proj: Linear::new(
                d,
                inter,
                seeded_vec(inter * d, seed.wrapping_add(9), d_scale),
                None,
            ),
            down_proj: Linear::new(
                inter,
                d,
                seeded_vec(d * inter, seed.wrapping_add(10), inter_scale),
                None,
            ),
            shared_head_norm: RmsNorm::new(
                d,
                cfg.rms_norm_eps,
                seeded_vec(d, seed.wrapping_add(11), 0.25)
                    .into_iter()
                    .map(|x| 1.0 + x)
                    .collect(),
            ),
            embed_tokens: seeded_vec(v * d, seed.wrapping_add(12), 0.5),
            lm_head: Linear::new(
                d,
                v,
                seeded_vec(v * d, seed.wrapping_add(13), d_scale),
                None,
            ),
        }
    }

    fn require_checkpoint_tensor<S: std::hash::BuildHasher>(
        tensors: &HashMap<String, Vec<f32>, S>,
        name: &str,
        fallback_alias: Option<&str>,
        expected_len: usize,
    ) -> flm_common::Result<Vec<f32>> {
        let Some(vec) = tensors
            .get(name)
            .or_else(|| fallback_alias.and_then(|alias| tensors.get(alias)))
        else {
            return Err(flm_common::Error::MissingTensor(name.to_owned()));
        };
        if vec.len() != expected_len {
            return Err(flm_common::Error::InvalidShape(format!(
                "MTP checkpoint tensor '{name}' has {} elements, expected {expected_len}",
                vec.len()
            )));
        }
        Ok(vec.clone())
    }

    fn normalize_config(cfg: MtpConfig) -> MtpConfig {
        let d = cfg.d_model.max(1);
        let num_heads = if cfg.num_heads > 0 && d.is_multiple_of(cfg.num_heads) {
            cfg.num_heads
        } else if d >= DEFAULT_NUM_HEADS && d.is_multiple_of(DEFAULT_NUM_HEADS) {
            DEFAULT_NUM_HEADS
        } else {
            1
        };
        MtpConfig {
            d_model: d,
            vocab_size: cfg.vocab_size.max(1),
            num_heads,
            intermediate_size: cfg.intermediate_size.max(1),
            rms_norm_eps: cfg.rms_norm_eps,
            rope_theta: if cfg.rope_theta > 0.0 {
                cfg.rope_theta
            } else {
                DEFAULT_MTP_ROPE_THETA
            },
        }
    }

    /// Load a validated [`MtpModule`] from checkpoint float tensors matching `names` (`nextn.*` or `mtp.*`)
    /// without PRNG seeding (`L166.B.3`).
    ///
    /// # Errors
    /// Returns [`flm_common::Error::MissingTensor`] if any required norm, attention, MLP, or head tensor is absent,
    /// or [`flm_common::Error::InvalidShape`] if any tensor length does not match `config`.
    pub fn try_from_checkpoint_tensors<S: std::hash::BuildHasher>(
        config: MtpConfig,
        names: &MtpTensorNames,
        tensors: &HashMap<String, Vec<f32>, S>,
    ) -> flm_common::Result<Self> {
        let cfg = Self::normalize_config(config);
        let d = cfg.d_model;
        let v = cfg.vocab_size;
        let inter = cfg.intermediate_size;
        let eps = cfg.rms_norm_eps;

        let enorm_w = Self::require_checkpoint_tensor(tensors, &names.enorm, None, d)?;
        let hnorm_w = Self::require_checkpoint_tensor(tensors, &names.hnorm, None, d)?;
        let eh_proj_w = Self::require_checkpoint_tensor(tensors, &names.eh_proj, None, d * 2 * d)?;
        let in_ln_w = Self::require_checkpoint_tensor(tensors, &names.input_layernorm, None, d)?;
        let q_w = Self::require_checkpoint_tensor(tensors, &names.q_proj, None, d * d)?;
        let k_w = Self::require_checkpoint_tensor(tensors, &names.k_proj, None, d * d)?;
        let v_w = Self::require_checkpoint_tensor(tensors, &names.v_proj, None, d * d)?;
        let o_w = Self::require_checkpoint_tensor(tensors, &names.o_proj, None, d * d)?;
        let post_ln_w =
            Self::require_checkpoint_tensor(tensors, &names.post_attention_layernorm, None, d)?;
        let gate_w = Self::require_checkpoint_tensor(tensors, &names.gate_proj, None, inter * d)?;
        let up_w = Self::require_checkpoint_tensor(tensors, &names.up_proj, None, inter * d)?;
        let down_w = Self::require_checkpoint_tensor(tensors, &names.down_proj, None, d * inter)?;
        let head_ln_w = Self::require_checkpoint_tensor(tensors, &names.shared_head_norm, None, d)?;
        let embed_w = Self::require_checkpoint_tensor(
            tensors,
            &names.embed_tokens,
            Some(TENSOR_ALIAS_EMBED_TOKENS),
            v * d,
        )?;
        let lm_head_w = Self::require_checkpoint_tensor(
            tensors,
            &names.lm_head,
            Some(TENSOR_ALIAS_LM_HEAD),
            v * d,
        )?;

        Ok(Self {
            config: cfg,
            enorm: RmsNorm::new(d, eps, enorm_w),
            hnorm: RmsNorm::new(d, eps, hnorm_w),
            eh_proj: Linear::new(2 * d, d, eh_proj_w, None),
            input_layernorm: RmsNorm::new(d, eps, in_ln_w),
            q_proj: Linear::new(d, d, q_w, None),
            k_proj: Linear::new(d, d, k_w, None),
            v_proj: Linear::new(d, d, v_w, None),
            o_proj: Linear::new(d, d, o_w, None),
            post_attention_layernorm: RmsNorm::new(d, eps, post_ln_w),
            gate_proj: Linear::new(d, inter, gate_w, None),
            up_proj: Linear::new(d, inter, up_w, None),
            down_proj: Linear::new(inter, d, down_w, None),
            shared_head_norm: RmsNorm::new(d, eps, head_ln_w),
            embed_tokens: embed_w,
            lm_head: Linear::new(d, v, lm_head_w, None),
        })
    }

    /// Extract present `f32` checkpoint tensors matching any candidate [`MtpTensorNames`] layout
    /// (plus shared `model.embed_tokens.weight` / `lm_head.weight` aliases) from a `.safetensors`
    /// archive (`L179.C`).
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if the `.safetensors` header is invalid or decoding any present tensor fails.
    pub fn collect_safetensors_tensors(
        st: &flm_safetensors::SafeTensors,
        name_sets: &[&MtpTensorNames],
    ) -> flm_common::Result<HashMap<String, Vec<f32>>> {
        let is_float_dtype = |dtype: flm_common::DType| {
            matches!(
                dtype,
                flm_common::DType::F32 | flm_common::DType::F16 | flm_common::DType::BF16
            )
        };
        let mut tensors = HashMap::new();
        for names in name_sets {
            for key in names.all_keys() {
                if !tensors.contains_key(key)
                    && st.desc(key).is_some_and(|desc| is_float_dtype(desc.dtype))
                {
                    tensors.insert(
                        key.to_owned(),
                        crate::loader::tensors::load_tensor_as_f32(st, key)?,
                    );
                }
            }
        }
        for alias in TENSOR_SHARED_ALIASES {
            if !tensors.contains_key(alias)
                && st
                    .desc(alias)
                    .is_some_and(|desc| is_float_dtype(desc.dtype))
            {
                tensors.insert(
                    alias.to_owned(),
                    crate::loader::tensors::load_tensor_as_f32(st, alias)?,
                );
            }
        }
        Ok(tensors)
    }

    /// Load a validated [`MtpModule`] directly from a `.safetensors` byte archive (`L166.B.3`).
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if the archive is malformed, any tensor in `names` is missing, or shapes mismatch.
    pub fn from_safetensors(
        bytes: &[u8],
        config: MtpConfig,
        names: &MtpTensorNames,
    ) -> flm_common::Result<Self> {
        let st = flm_safetensors::SafeTensors::from_bytes(bytes)?;
        let tensors = Self::collect_safetensors_tensors(&st, &[names])?;
        Self::try_from_checkpoint_tensors(config, names, &tensors)
    }

    /// Execute one neural MTP step (`L110.J.1`):
    /// `cur = eh_proj([enorm(embed(y_t)) || hnorm(h_t)])`
    /// followed by the 1-layer causal MTP decoder block, `shared_head_norm`, and `lm_head`.
    ///
    /// Returns the MTP block output hidden state `h_{t+1}^{MTP}` (`[d_model]`).
    pub fn forward_step(
        &self,
        token_id: u32,
        trunk_hidden: &[f32],
        state: &mut MtpState,
        logits_out: &mut [f32],
    ) -> Vec<f32> {
        let d_dim = self.config.d_model;
        let tok_idx = (token_id as usize) % self.config.vocab_size;
        let embed_start = tok_idx * d_dim;
        let embed_end = embed_start + d_dim;
        let embed_slice = self.embed_tokens.get(embed_start..embed_end).unwrap_or(&[]);

        let mut e_normed = vec![0.0_f32; d_dim];
        self.enorm.forward(embed_slice, &mut e_normed);

        let mut h_in = vec![0.0_f32; d_dim];
        let copy_len = d_dim.min(trunk_hidden.len());
        if let (Some(dst), Some(src)) = (h_in.get_mut(..copy_len), trunk_hidden.get(..copy_len)) {
            dst.copy_from_slice(src);
        }
        let mut h_normed = vec![0.0_f32; d_dim];
        self.hnorm.forward(&h_in, &mut h_normed);

        let mut eh_concat = Vec::with_capacity(2 * d_dim);
        eh_concat.extend_from_slice(&e_normed);
        eh_concat.extend_from_slice(&h_normed);

        let mut cur = vec![0.0_f32; d_dim];
        self.eh_proj.forward(&eh_concat, &mut cur);

        // 1-layer MTP decoder block: Causal Attention + Residual
        let mut norm1 = vec![0.0_f32; d_dim];
        self.input_layernorm.forward(&cur, &mut norm1);

        let mut q_vec = vec![0.0_f32; d_dim];
        let mut k_vec = vec![0.0_f32; d_dim];
        let mut v_vec = vec![0.0_f32; d_dim];
        self.q_proj.forward(&norm1, &mut q_vec);
        self.k_proj.forward(&norm1, &mut k_vec);
        self.v_proj.forward(&norm1, &mut v_vec);

        let num_heads = self.config.num_heads.max(1);
        let head_dim = d_dim.checked_div(num_heads).unwrap_or(1);
        let pos = state.len();
        apply_rotary_inplace(&mut q_vec, pos, head_dim, self.config.rope_theta);
        apply_rotary_inplace(&mut k_vec, pos, head_dim, self.config.rope_theta);
        state.k_cache.push(k_vec);
        state.v_cache.push(v_vec);

        let head_dim_f32 = u16::try_from(head_dim).map_or(f32::MAX, f32::from);
        let scale = head_dim_f32.powf(-0.5);
        let seq_len = state.k_cache.len();
        let mut attn_concat = vec![0.0_f32; d_dim];

        for head_idx in 0..num_heads {
            let h_start = head_idx * head_dim;
            let h_end = h_start + head_dim;
            let q_h = q_vec.get(h_start..h_end).unwrap_or(&[]);
            let mut scores = Vec::with_capacity(seq_len);
            let mut max_s = f32::NEG_INFINITY;
            for step_idx in 0..seq_len {
                let k_h = state
                    .k_cache
                    .get(step_idx)
                    .and_then(|row| row.get(h_start..h_end))
                    .unwrap_or(&[]);
                let dot: f32 = q_h.iter().zip(k_h.iter()).map(|(&qa, &kb)| qa * kb).sum();
                let score = dot * scale;
                if score > max_s {
                    max_s = score;
                }
                scores.push(score);
            }
            let mut sum_exp = 0.0_f32;
            for score_val in &mut scores {
                *score_val = (*score_val - max_s).exp();
                sum_exp += *score_val;
            }
            let inv_sum = if sum_exp > 0.0 { 1.0 / sum_exp } else { 0.0 };
            if let Some(out_h) = attn_concat.get_mut(h_start..h_end) {
                for (step_idx, &weight) in scores.iter().enumerate() {
                    let prob = weight * inv_sum;
                    let v_h = state
                        .v_cache
                        .get(step_idx)
                        .and_then(|row| row.get(h_start..h_end))
                        .unwrap_or(&[]);
                    for (dst, &val) in out_h.iter_mut().zip(v_h.iter()) {
                        *dst += prob * val;
                    }
                }
            }
        }

        let mut attn_proj = vec![0.0_f32; d_dim];
        self.o_proj.forward(&attn_concat, &mut attn_proj);
        for (c_val, &a_val) in cur.iter_mut().zip(attn_proj.iter()) {
            *c_val += a_val;
        }

        // SwiGLU MLP + Residual
        let mut norm2 = vec![0.0_f32; d_dim];
        self.post_attention_layernorm.forward(&cur, &mut norm2);
        let inter = self.config.intermediate_size;
        let mut gate = vec![0.0_f32; inter];
        let mut up = vec![0.0_f32; inter];
        self.gate_proj.forward(&norm2, &mut gate);
        self.up_proj.forward(&norm2, &mut up);
        for (g_val, &u_val) in gate.iter_mut().zip(up.iter()) {
            let silu = *g_val / (1.0 + (-*g_val).exp());
            *g_val = silu * u_val;
        }
        let mut mlp_out = vec![0.0_f32; d_dim];
        self.down_proj.forward(&gate, &mut mlp_out);
        for (c_val, &m_val) in cur.iter_mut().zip(mlp_out.iter()) {
            *c_val += m_val;
        }

        state.hidden_history.push(cur.clone());

        // Final `shared_head_norm` + `lm_head`
        let mut head_normed = vec![0.0_f32; d_dim];
        self.shared_head_norm.forward(&cur, &mut head_normed);
        if let Some(logits_slice) = logits_out.get_mut(..self.config.vocab_size) {
            self.lm_head.forward(&head_normed, logits_slice);
        }
        cur
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_mtp_config_rope_theta_affects_multi_step_rotary_attention() {
        let cfg_short = MtpConfig::new(32, 128).with_rope_theta(10_000.0);
        let cfg_long = MtpConfig::new(32, 128).with_rope_theta(6_000_000.0);
        let mod_short = MtpModule::seeded_with_config(cfg_short, 123);
        let mod_long = MtpModule::seeded_with_config(cfg_long, 123);

        let mut state_short = MtpState::new();
        let mut state_long = MtpState::new();
        let h0 = vec![0.35_f32; 32];
        let h1 = vec![-0.45_f32; 32];
        let mut logits_short = vec![0.0_f32; 128];
        let mut logits_long = vec![0.0_f32; 128];

        let h_out_short_0 = mod_short.forward_step(7, &h0, &mut state_short, &mut logits_short);
        let h_out_long_0 = mod_long.forward_step(7, &h0, &mut state_long, &mut logits_long);
        let h_out_short_1 = mod_short.forward_step(19, &h1, &mut state_short, &mut logits_short);
        let h_out_long_1 = mod_long.forward_step(19, &h1, &mut state_long, &mut logits_long);
        assert_eq!(h_out_short_0.len(), 32);
        assert_eq!(h_out_long_0.len(), 32);
        assert_eq!(h_out_short_1.len(), 32);
        assert_eq!(h_out_long_1.len(), 32);

        let max_diff = logits_short
            .iter()
            .zip(logits_long.iter())
            .fold(0.0_f32, |acc, (&a, &b)| acc.max((a - b).abs()));
        assert!(
            max_diff > 1e-5,
            "distinct rope_theta values must produce distinct MTP logits at pos >= 1 (max_diff={max_diff})"
        );
    }
}
