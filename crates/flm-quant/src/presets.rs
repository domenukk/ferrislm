//! Quantization mix presets and per-tensor type resolution rules (`L144.C.1`).
//!
//! Faithful reproduction of `llama_tensor_get_type_impl` from `llama.cpp/src/llama-quant.cpp`.

use flm_common::policy::WeightScheme;
use flm_safetensors::GgufTensorType;
use serde::{Deserialize, Serialize};

use crate::QuantError;

/// Closed set of upstream quantization mix presets (`L144.C.1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum QuantMixPreset {
    /// `Q4_K_M`: Mostly `Q4_K` with `Q6_K` on sensitive attention-v and ffn-down layers.
    Q4KM,
    /// `Q4_K_S`: Mostly `Q4_K` with `Q5_K` on early attention-v and ffn-down layers.
    Q4KS,
    /// `Q5_K_M`: Mostly `Q5_K` with `Q6_K` on sensitive attention-v and ffn-down layers.
    Q5KM,
    /// `Q5_K_S`: Uniform `Q5_K` with `Q6_K` output head.
    Q5KS,
    /// `Q6_K`: Uniform 6-bit quantization.
    Q6K,
    /// `Q8_0`: Uniform 8-bit quantization.
    Q80,
    /// `IQ4_XS`: 4-bit non-linear super-block with `Q5_K` early ffn-down fallback.
    Iq4Xs,
    /// `IQ4_NL`: 4-bit non-linear codebook with `Q5_K` early ffn-down fallback.
    Iq4Nl,
    /// `MXFP4_MOE`: `MXFP4` for routed expert tensors and `Q8_0` for non-MoE tensors.
    Mxfp4Moe,
}

impl QuantMixPreset {
    /// Parse a preset identifier string case-insensitively.
    ///
    /// # Errors
    /// Returns [`QuantError`] if the preset name is unrecognized.
    pub fn parse(s: &str) -> Result<Self, QuantError> {
        let norm = s.trim().to_ascii_lowercase().replace('-', "_");
        match norm.as_str() {
            "q4_k_m" | "q4km" => Ok(Self::Q4KM),
            "q4_k_s" | "q4ks" => Ok(Self::Q4KS),
            "q5_k_m" | "q5km" => Ok(Self::Q5KM),
            "q5_k_s" | "q5ks" => Ok(Self::Q5KS),
            "q6_k" | "q6k" => Ok(Self::Q6K),
            "q8_0" | "q80" => Ok(Self::Q80),
            "iq4_xs" | "iq4xs" => Ok(Self::Iq4Xs),
            "iq4_nl" | "iq4nl" => Ok(Self::Iq4Nl),
            "mxfp4_moe" | "mxfp4moe" => Ok(Self::Mxfp4Moe),
            _ => Err(QuantError::InvalidInput(format!(
                "unsupported quantization preset '{s}' (expected Q4_K_M, Q4_K_S, Q5_K_M, Q5_K_S, Q6_K, Q8_0, IQ4_XS, IQ4_NL, or MXFP4_MOE)"
            ))),
        }
    }

    /// Canonical lowercase identifier name matching `llama.cpp`.
    #[must_use]
    pub const fn as_str(&self) -> &'static str {
        match self {
            Self::Q4KM => "q4_k_m",
            Self::Q4KS => "q4_k_s",
            Self::Q5KM => "q5_k_m",
            Self::Q5KS => "q5_k_s",
            Self::Q6K => "q6_k",
            Self::Q80 => "q8_0",
            Self::Iq4Xs => "iq4_xs",
            Self::Iq4Nl => "iq4_nl",
            Self::Mxfp4Moe => "mxfp4_moe",
        }
    }

    /// Default baseline target scheme for non-overridden projections in this preset.
    #[must_use]
    pub const fn default_scheme(&self) -> WeightScheme {
        match self {
            Self::Q4KM | Self::Q4KS => WeightScheme::Q4K,
            Self::Q5KM | Self::Q5KS => WeightScheme::Q5K,
            Self::Q6K => WeightScheme::Q6K,
            Self::Q80 | Self::Mxfp4Moe => WeightScheme::Affine8 {
                group: DEFAULT_PRESET_GROUP_SIZE,
            },
            Self::Iq4Xs => WeightScheme::Iq4Xs,
            Self::Iq4Nl => WeightScheme::Iq4Nl,
        }
    }

    /// Default baseline GGUF element type for this preset.
    #[must_use]
    pub const fn default_gguf_type(&self) -> GgufTensorType {
        match self {
            Self::Q4KM | Self::Q4KS => GgufTensorType::Q4K,
            Self::Q5KM | Self::Q5KS => GgufTensorType::Q5K,
            Self::Q6K => GgufTensorType::Q6K,
            Self::Q80 | Self::Mxfp4Moe => GgufTensorType::Q8_0,
            Self::Iq4Xs => GgufTensorType::Iq4Xs,
            Self::Iq4Nl => GgufTensorType::Iq4Nl,
        }
    }

    /// Ordered rules representing this preset's per-tensor quantization policy.
    #[must_use]
    pub fn rules(&self) -> Vec<TensorTypeRule> {
        match self {
            Self::Q4KM | Self::Q5KM => vec![
                TensorTypeRule {
                    role: TensorRole::Output,
                    layers: LayerPredicate::All,
                    scheme: WeightScheme::Q6K,
                },
                TensorTypeRule {
                    role: TensorRole::AttentionV,
                    layers: LayerPredicate::UseMoreBits,
                    scheme: WeightScheme::Q6K,
                },
                TensorTypeRule {
                    role: TensorRole::FfnDown,
                    layers: LayerPredicate::UseMoreBits,
                    scheme: WeightScheme::Q6K,
                },
            ],
            Self::Q4KS => vec![
                TensorTypeRule {
                    role: TensorRole::Output,
                    layers: LayerPredicate::All,
                    scheme: WeightScheme::Q6K,
                },
                TensorTypeRule {
                    role: TensorRole::AttentionV,
                    layers: LayerPredicate::Range(0, 4),
                    scheme: WeightScheme::Q5K,
                },
                TensorTypeRule {
                    role: TensorRole::FfnDown,
                    layers: LayerPredicate::FirstEighth,
                    scheme: WeightScheme::Q5K,
                },
            ],
            Self::Q5KS | Self::Q6K => vec![TensorTypeRule {
                role: TensorRole::Output,
                layers: LayerPredicate::All,
                scheme: WeightScheme::Q6K,
            }],
            Self::Q80 => vec![TensorTypeRule {
                role: TensorRole::Output,
                layers: LayerPredicate::All,
                scheme: WeightScheme::Affine8 {
                    group: DEFAULT_PRESET_GROUP_SIZE,
                },
            }],
            Self::Iq4Xs | Self::Iq4Nl => vec![
                TensorTypeRule {
                    role: TensorRole::Output,
                    layers: LayerPredicate::All,
                    scheme: WeightScheme::Q6K,
                },
                TensorTypeRule {
                    role: TensorRole::FfnDown,
                    layers: LayerPredicate::FirstEighth,
                    scheme: WeightScheme::Q5K,
                },
            ],
            Self::Mxfp4Moe => vec![
                TensorTypeRule {
                    role: TensorRole::Output,
                    layers: LayerPredicate::All,
                    scheme: WeightScheme::Affine8 {
                        group: DEFAULT_PRESET_GROUP_SIZE,
                    },
                },
                TensorTypeRule {
                    role: TensorRole::FfnUp,
                    layers: LayerPredicate::All,
                    scheme: WeightScheme::Mxfp4,
                },
                TensorTypeRule {
                    role: TensorRole::FfnGate,
                    layers: LayerPredicate::All,
                    scheme: WeightScheme::Mxfp4,
                },
                TensorTypeRule {
                    role: TensorRole::FfnDown,
                    layers: LayerPredicate::All,
                    scheme: WeightScheme::Mxfp4,
                },
            ],
        }
    }
}

const DEFAULT_PRESET_GROUP_SIZE: usize = 32;

const TENSOR_OUTPUT_WEIGHT: &str = "output.weight";
const TENSOR_LM_HEAD_WEIGHT: &str = "lm_head.weight";
const TENSOR_TOKEN_EMBD_WEIGHT: &str = "token_embd.weight";
const TENSOR_PER_LAYER_TOKEN_EMBD_WEIGHT: &str = "per_layer_token_embd.weight";
const SUFFIX_EMBED_TOKENS_WEIGHT: &str = "embed_tokens.weight";
const SUFFIX_WTE_WEIGHT: &str = "wte.weight";
const PAT_ATTN_QKV_WEIGHT: &str = "attn_qkv.weight";
const PAT_ATTN_KV_B_WEIGHT: &str = "attn_kv_b.weight";
const PAT_ATTN_V_WEIGHT: &str = "attn_v.weight";
const SUFFIX_V_PROJ_WEIGHT: &str = "v_proj.weight";
const PAT_ATTN_K_WEIGHT: &str = "attn_k.weight";
const SUFFIX_K_PROJ_WEIGHT: &str = "k_proj.weight";
const PAT_ATTN_Q_WEIGHT: &str = "attn_q.weight";
const SUFFIX_Q_PROJ_WEIGHT: &str = "q_proj.weight";
const PAT_ATTN_OUTPUT_WEIGHT: &str = "attn_output.weight";
const SUFFIX_O_PROJ_WEIGHT: &str = "o_proj.weight";
const SUFFIX_OUT_PROJ_WEIGHT: &str = "out_proj.weight";
const PAT_FFN_UP: &str = "ffn_up";
const SUFFIX_UP_PROJ_WEIGHT: &str = "up_proj.weight";
const PAT_FFN_GATE: &str = "ffn_gate";
const SUFFIX_GATE_PROJ_WEIGHT: &str = "gate_proj.weight";
const PAT_FFN_DOWN: &str = "ffn_down";
const SUFFIX_DOWN_PROJ_WEIGHT: &str = "down_proj.weight";

const GGUF_BLK_PREFIX: &str = "blk.";
const SAFETENSORS_LAYERS_PREFIX: &str = "layers.";
const TENSOR_NORM_WEIGHT: &str = "norm.weight";
const PAT_NORM_UNDERSCORE_WEIGHT: &str = "_norm.weight";
const SUFFIX_DOT_NORM_WEIGHT: &str = ".norm.weight";
const NON_QUANTIZED_PATTERNS: &[&str] = &[
    "ffn_gate_inp.weight",
    "ffn_gate_tid2eid.weight",
    "altup",
    "laurel",
    "per_layer_model_proj",
    "ssm_conv1d",
    "shortconv.conv.weight",
    "indexer.k_proj.weight",
    "indexer.q_proj.weight",
    "time_mix_",
    "attn_rel_b.weight",
    ".position_embd",
    "sam.pos_embd",
    "sam.neck.",
    "sam.net_",
    ".rel_pos",
    ".patch_embd",
    ".patch_merger",
    "a.rvq.codebook",
    "mm.a.code_embd",
];

/// Abstract semantic role of a model tensor used for quantization policy dispatch.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TensorRole {
    /// Token embedding weights (`token_embd.weight`, `model.embed_tokens.weight`).
    TokenEmbd,
    /// Attention query projection (`attn_q.weight`, `q_proj.weight`).
    AttentionQ,
    /// Attention key projection (`attn_k.weight`, `k_proj.weight`).
    AttentionK,
    /// Attention value projection (`attn_v.weight`, `v_proj.weight`).
    AttentionV,
    /// Fused attention QKV projection (`attn_qkv.weight`).
    AttentionQkv,
    /// MLA / latent attention KV projection (`attn_kv_b.weight`).
    AttentionKvB,
    /// Attention output projection (`attn_output.weight`, `o_proj.weight`).
    AttentionOutput,
    /// MLP / FFN up projection (`ffn_up.weight`, `up_proj.weight`).
    FfnUp,
    /// MLP / FFN gate projection (`ffn_gate.weight`, `gate_proj.weight`).
    FfnGate,
    /// MLP / FFN down projection (`ffn_down.weight`, `down_proj.weight`).
    FfnDown,
    /// Vocabulary output projection head (`output.weight`, `lm_head.weight`).
    Output,
    /// Other unquantized or pass-through tensors (layer norms, bias, rotes).
    Other,
}

impl TensorRole {
    /// Classify a tensor name into a canonical semantic role.
    #[must_use]
    pub fn from_name(name: &str) -> Self {
        if name == TENSOR_OUTPUT_WEIGHT || name == TENSOR_LM_HEAD_WEIGHT {
            return Self::Output;
        }
        if name == TENSOR_TOKEN_EMBD_WEIGHT
            || name == TENSOR_PER_LAYER_TOKEN_EMBD_WEIGHT
            || name.ends_with(SUFFIX_EMBED_TOKENS_WEIGHT)
            || name.ends_with(SUFFIX_WTE_WEIGHT)
        {
            return Self::TokenEmbd;
        }
        if name.contains(PAT_ATTN_QKV_WEIGHT) {
            return Self::AttentionQkv;
        }
        if name.contains(PAT_ATTN_KV_B_WEIGHT) {
            return Self::AttentionKvB;
        }
        if name.contains(PAT_ATTN_V_WEIGHT) || name.ends_with(SUFFIX_V_PROJ_WEIGHT) {
            return Self::AttentionV;
        }
        if name.contains(PAT_ATTN_K_WEIGHT) || name.ends_with(SUFFIX_K_PROJ_WEIGHT) {
            return Self::AttentionK;
        }
        if name.contains(PAT_ATTN_Q_WEIGHT) || name.ends_with(SUFFIX_Q_PROJ_WEIGHT) {
            return Self::AttentionQ;
        }
        if name.contains(PAT_ATTN_OUTPUT_WEIGHT)
            || name.ends_with(SUFFIX_O_PROJ_WEIGHT)
            || name.ends_with(SUFFIX_OUT_PROJ_WEIGHT)
        {
            return Self::AttentionOutput;
        }
        if name.contains(PAT_FFN_UP) || name.ends_with(SUFFIX_UP_PROJ_WEIGHT) {
            return Self::FfnUp;
        }
        if name.contains(PAT_FFN_GATE) || name.ends_with(SUFFIX_GATE_PROJ_WEIGHT) {
            return Self::FfnGate;
        }
        if name.contains(PAT_FFN_DOWN) || name.ends_with(SUFFIX_DOWN_PROJ_WEIGHT) {
            return Self::FfnDown;
        }
        Self::Other
    }

    /// Whether this role is an attention V tensor (more sensitive to quantization precision).
    #[must_use]
    pub const fn is_attn_v(&self) -> bool {
        matches!(
            self,
            Self::AttentionV | Self::AttentionQkv | Self::AttentionKvB
        )
    }

    /// Whether this role is an FFN / expert MLP projection (`FfnUp`, `FfnGate`, or `FfnDown`).
    #[must_use]
    pub const fn is_ffn_proj(&self) -> bool {
        matches!(self, Self::FfnUp | Self::FfnGate | Self::FfnDown)
    }
}

/// Layer predicate selector for conditional quantization rules (`L144.C.1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum LayerPredicate {
    /// Applies unconditionally across all layers.
    All,
    /// Applies to the first eighth of layers: `i < n_layers / 8`.
    FirstEighth,
    /// Applies to the last eighth of layers: `i >= 7 * n_layers / 8`.
    LastEighth,
    /// Exact upstream `llama.cpp` predicate: `i < n/8 || i >= 7n/8 || (i - n/8) % 3 == 2`.
    UseMoreBits,
    /// Half-open index range: `start <= i < end`.
    Range(usize, usize),
}

impl LayerPredicate {
    /// Check whether this predicate matches the given layer index.
    #[must_use]
    pub const fn matches(&self, layer: usize, total_layers: usize) -> bool {
        match *self {
            Self::All => true,
            Self::FirstEighth => layer < (total_layers >> 3),
            Self::LastEighth => layer >= (7 * total_layers) >> 3,
            Self::UseMoreBits => {
                let first_eighth = total_layers >> 3;
                let last_eighth = (7 * total_layers) >> 3;
                if layer < first_eighth || layer >= last_eighth {
                    true
                } else {
                    (layer - first_eighth) % 3 == 2
                }
            }
            Self::Range(start, end) => layer >= start && layer < end,
        }
    }
}

/// A single per-tensor quantization rule mapping a role and layer predicate to a weight scheme.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct TensorTypeRule {
    /// Target semantic role.
    pub role: TensorRole,
    /// Layer selector predicate.
    pub layers: LayerPredicate,
    /// Target quantization scheme.
    pub scheme: WeightScheme,
}

impl TensorTypeRule {
    /// Construct a new tensor type rule.
    #[must_use]
    pub const fn new(role: TensorRole, layers: LayerPredicate, scheme: WeightScheme) -> Self {
        Self {
            role,
            layers,
            scheme,
        }
    }

    /// Convert the target scheme to the corresponding [`GgufTensorType`].
    #[must_use]
    pub const fn gguf_type(&self) -> GgufTensorType {
        weight_scheme_to_gguf(self.scheme)
    }
}

/// Convert [`WeightScheme`] to [`GgufTensorType`].
#[must_use]
pub const fn weight_scheme_to_gguf(scheme: WeightScheme) -> GgufTensorType {
    match scheme {
        WeightScheme::Plain | WeightScheme::Fp8E4m3 { .. } => GgufTensorType::F16,
        WeightScheme::Affine4 { .. }
        | WeightScheme::Gptq4 { .. }
        | WeightScheme::Awq4 { .. }
        | WeightScheme::Mxfp4 => GgufTensorType::Q4_0,
        WeightScheme::Affine8 { .. } => GgufTensorType::Q8_0,
        WeightScheme::Q4K => GgufTensorType::Q4K,
        WeightScheme::Iq4Nl => GgufTensorType::Iq4Nl,
        WeightScheme::Q6K => GgufTensorType::Q6K,
        WeightScheme::Q5K => GgufTensorType::Q5K,
        WeightScheme::Q3K => GgufTensorType::Q3K,
        WeightScheme::Q2K => GgufTensorType::Q2K,
        WeightScheme::Iq4Xs => GgufTensorType::Iq4Xs,
    }
}

/// Convert [`GgufTensorType`] to [`WeightScheme`].
#[must_use]
pub const fn gguf_to_weight_scheme(t: GgufTensorType) -> WeightScheme {
    match t {
        GgufTensorType::Q4_0
        | GgufTensorType::Q4_1
        | GgufTensorType::Q5_0
        | GgufTensorType::Q5_1 => WeightScheme::Affine4 {
            group: DEFAULT_PRESET_GROUP_SIZE,
        },
        GgufTensorType::Q8_0 | GgufTensorType::Q8_1 | GgufTensorType::Q8K => {
            WeightScheme::Affine8 {
                group: DEFAULT_PRESET_GROUP_SIZE,
            }
        }
        GgufTensorType::Q4K => WeightScheme::Q4K,
        GgufTensorType::Q5K => WeightScheme::Q5K,
        GgufTensorType::Q6K => WeightScheme::Q6K,
        GgufTensorType::Q3K => WeightScheme::Q3K,
        GgufTensorType::Q2K => WeightScheme::Q2K,
        GgufTensorType::Iq4Xs => WeightScheme::Iq4Xs,
        GgufTensorType::Iq4Nl => WeightScheme::Iq4Nl,
        GgufTensorType::Mxfp4 => WeightScheme::Mxfp4,
        _ => WeightScheme::Plain,
    }
}

fn parse_layer_after_prefix(name: &str, prefix: &str) -> Option<usize> {
    let pos = name.find(prefix)?;
    let start = pos.checked_add(prefix.len())?;
    let after = name.get(start..)?;
    let dot = after.find('.')?;
    let digits = after.get(..dot)?;
    match digits.parse::<usize>() {
        Ok(idx) => Some(idx),
        Err(err) => {
            tracing::trace!(prefix, error = %err, "not a numeric layer index in tensor prefix");
            None
        }
    }
}

/// Parse layer index from a GGUF (`blk.N.`) or `SafeTensors` (`layers.N.`) tensor name.
#[must_use]
pub fn parse_layer_from_name(name: &str) -> Option<usize> {
    parse_layer_after_prefix(name, GGUF_BLK_PREFIX)
        .or_else(|| parse_layer_after_prefix(name, SAFETENSORS_LAYERS_PREFIX))
}

/// Check if a tensor allows quantization under upstream rules.
#[must_use]
pub fn tensor_allows_quantization(name: &str, shape: &[usize]) -> bool {
    if shape.len() < 2 {
        return false;
    }
    if name.contains(PAT_NORM_UNDERSCORE_WEIGHT)
        || name.ends_with(SUFFIX_DOT_NORM_WEIGHT)
        || name == TENSOR_NORM_WEIGHT
    {
        return false;
    }
    !NON_QUANTIZED_PATTERNS.iter().any(|pat| name.contains(pat))
}

/// Faithfully reproduce `llama_tensor_get_type_impl` from `llama.cpp/src/llama-quant.cpp` (`L144.C.1`).
#[must_use]
pub fn llama_tensor_get_type_impl(
    preset: QuantMixPreset,
    role: TensorRole,
    layer_idx: Option<usize>,
    n_layers: usize,
    has_imatrix: bool,
    n_gqa: usize,
    has_tied_embeddings: bool,
) -> GgufTensorType {
    if role == TensorRole::Output || (has_tied_embeddings && role == TensorRole::TokenEmbd) {
        if preset == QuantMixPreset::Mxfp4Moe || preset == QuantMixPreset::Q80 {
            return GgufTensorType::Q8_0;
        }
        return GgufTensorType::Q6K;
    }

    if preset == QuantMixPreset::Mxfp4Moe {
        if role.is_ffn_proj() {
            return weight_scheme_to_gguf(WeightScheme::Mxfp4);
        }
        return preset.default_gguf_type();
    }

    if role == TensorRole::TokenEmbd {
        return preset.default_gguf_type();
    }

    if role.is_attn_v() {
        match preset {
            QuantMixPreset::Q4KM | QuantMixPreset::Q5KM => {
                if let Some(i) = layer_idx
                    && LayerPredicate::UseMoreBits.matches(i, n_layers)
                {
                    return GgufTensorType::Q6K;
                }
                return preset.default_gguf_type();
            }
            QuantMixPreset::Q4KS => {
                if let Some(i) = layer_idx
                    && i < 4
                {
                    return GgufTensorType::Q5K;
                }
                return GgufTensorType::Q4K;
            }
            QuantMixPreset::Iq4Nl | QuantMixPreset::Iq4Xs => {
                if n_gqa >= 4 {
                    return GgufTensorType::Q5K;
                }
                return preset.default_gguf_type();
            }
            QuantMixPreset::Q5KS => return GgufTensorType::Q5K,
            QuantMixPreset::Q6K => return GgufTensorType::Q6K,
            QuantMixPreset::Q80 | QuantMixPreset::Mxfp4Moe => return GgufTensorType::Q8_0,
        }
    }

    if role == TensorRole::FfnDown {
        match preset {
            QuantMixPreset::Q4KM => {
                if let Some(i) = layer_idx
                    && LayerPredicate::UseMoreBits.matches(i, n_layers)
                {
                    return GgufTensorType::Q6K;
                }
                return GgufTensorType::Q4K;
            }
            QuantMixPreset::Q4KS => {
                if let Some(i) = layer_idx
                    && LayerPredicate::FirstEighth.matches(i, n_layers)
                {
                    return GgufTensorType::Q5K;
                }
                return GgufTensorType::Q4K;
            }
            QuantMixPreset::Q5KM => {
                if let Some(i) = layer_idx
                    && LayerPredicate::UseMoreBits.matches(i, n_layers)
                {
                    return GgufTensorType::Q6K;
                }
                return GgufTensorType::Q5K;
            }
            QuantMixPreset::Iq4Nl | QuantMixPreset::Iq4Xs => {
                if !has_imatrix
                    && let Some(i) = layer_idx
                    && LayerPredicate::FirstEighth.matches(i, n_layers)
                {
                    return GgufTensorType::Q5K;
                }
                return preset.default_gguf_type();
            }
            QuantMixPreset::Q5KS => return GgufTensorType::Q5K,
            QuantMixPreset::Q6K => return GgufTensorType::Q6K,
            QuantMixPreset::Q80 | QuantMixPreset::Mxfp4Moe => return GgufTensorType::Q8_0,
        }
    }

    preset.default_gguf_type()
}

/// Model-level characteristics used for quantization planning heuristics.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct QuantizeModelFlags {
    /// Whether an importance matrix is present.
    pub has_imatrix: bool,
    /// Whether the model has tied word embeddings.
    pub has_tied_embeddings: bool,
}

/// Options configuring quantization planning and type resolution.
#[derive(Debug, Clone, Default)]
pub struct QuantizePlanOptions {
    /// Whether `--pure` is active (disables mixture heuristics).
    pub pure: bool,
    /// Keep output projection unquantized.
    pub leave_output_tensor: bool,
    /// Explicit output tensor type override.
    pub output_tensor_type: Option<GgufTensorType>,
    /// Explicit token embedding tensor type override.
    pub token_embedding_type: Option<GgufTensorType>,
    /// Substring / pattern overrides (`(pattern, target_type)`).
    pub tensor_type_overrides: Vec<(String, GgufTensorType)>,
    /// Model-level characteristics (imatrix presence, tied embeddings).
    pub model_flags: QuantizeModelFlags,
    /// GQA ratio (`n_head / n_head_kv`, defaults to 1).
    pub n_gqa: usize,
}

impl QuantizePlanOptions {
    /// Whether an importance matrix is present.
    #[must_use]
    pub const fn has_imatrix(&self) -> bool {
        self.model_flags.has_imatrix
    }

    /// Whether the model has tied word embeddings.
    #[must_use]
    pub const fn has_tied_embeddings(&self) -> bool {
        self.model_flags.has_tied_embeddings
    }
}

/// Resolve the target [`GgufTensorType`] for a given tensor.
#[must_use]
pub fn resolve_target_tensor_type(
    name: &str,
    shape: &[usize],
    original_type: GgufTensorType,
    preset: Option<QuantMixPreset>,
    total_layers: usize,
    options: &QuantizePlanOptions,
) -> GgufTensorType {
    if !tensor_allows_quantization(name, shape) {
        return original_type;
    }
    let role = TensorRole::from_name(name);
    if options.leave_output_tensor && role == TensorRole::Output {
        return original_type;
    }
    if let Some(target) = options.output_tensor_type
        && role == TensorRole::Output
    {
        return target;
    }
    if let Some(target) = options.token_embedding_type
        && role == TensorRole::TokenEmbd
    {
        return target;
    }
    for (pat, override_type) in &options.tensor_type_overrides {
        if name.contains(pat) {
            return *override_type;
        }
    }
    let Some(preset) = preset else {
        return original_type;
    };
    if options.pure {
        return preset.default_gguf_type();
    }
    let layer_idx = parse_layer_from_name(name);
    let n_gqa = if options.n_gqa > 0 { options.n_gqa } else { 1 };
    llama_tensor_get_type_impl(
        preset,
        role,
        layer_idx,
        total_layers,
        options.has_imatrix(),
        n_gqa,
        options.has_tied_embeddings(),
    )
}

/// Per-tensor planned quantization item in a dry-run plan.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PlannedTensor {
    /// Full tensor name.
    pub name: String,
    /// Original storage element type.
    pub original_type: String,
    /// Planned target element type.
    pub target_type: String,
    /// Tensor dimension shape.
    pub shape: Vec<usize>,
    /// Original unquantized byte size.
    pub original_bytes: usize,
    /// Planned quantized byte size.
    pub quantized_bytes: usize,
}

/// Comprehensive dry-run quantization plan matching `llama-quantize --dry-run`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct QuantizePlan {
    /// Quantization mix preset, if set.
    pub preset: Option<QuantMixPreset>,
    /// Per-tensor planned items.
    pub tensors: Vec<PlannedTensor>,
    /// Total original model bytes.
    pub total_original_bytes: usize,
    /// Total planned quantized bytes.
    pub total_quantized_bytes: usize,
    /// Average bits per weight.
    pub bits_per_weight: f64,
}

const MIB_SHIFT: usize = 20;
const MIB_MASK: usize = (1 << MIB_SHIFT) - 1;
const BYTES_PER_MIB_F64: f64 = 1_048_576.0;
const BITS_PER_BYTE_F64: f64 = 8.0;
const TWO_POW_32_F64: f64 = 4_294_967_296.0;

#[inline]
fn bytes_to_mib(bytes: usize) -> f64 {
    let mib_whole = bytes >> MIB_SHIFT;
    let remainder = bytes & MIB_MASK;
    let whole_f = match u32::try_from(mib_whole) {
        Ok(w) => f64::from(w),
        Err(_err) => 0.0,
    };
    let rem_f = match u32::try_from(remainder) {
        Ok(r) => f64::from(r),
        Err(_err) => 0.0,
    };
    whole_f + (rem_f / BYTES_PER_MIB_F64)
}

#[inline]
fn usize_to_f64(value: usize) -> f64 {
    let Ok(val_u64) = u64::try_from(value) else {
        return 0.0;
    };
    let [b0, b1, b2, b3, b4, b5, b6, b7] = val_u64.to_le_bytes();
    let low = u32::from_le_bytes([b0, b1, b2, b3]);
    let high = u32::from_le_bytes([b4, b5, b6, b7]);
    f64::from(high) * TWO_POW_32_F64 + f64::from(low)
}

impl QuantizePlan {
    /// Format the plan into the standard output string matching `llama-quantize --dry-run`.
    #[must_use]
    pub fn format_report(&self) -> String {
        let total = self.tensors.len();
        let mut lines = Vec::with_capacity(total + 3);
        let mut total_weights = 0usize;
        for (i, t) in self.tensors.iter().enumerate() {
            total_weights = total_weights.saturating_add(t.shape.iter().copied().product());
            let shape_str = if let [d0, d1] = t.shape.as_slice() {
                format!("{d1:>5}, {d0:>5}")
            } else if let [d0] = t.shape.as_slice() {
                format!("{d0:>5}")
            } else {
                format!("{:?}", t.shape)
            };
            let orig_mib = bytes_to_mib(t.original_bytes);
            let quant_mib = bytes_to_mib(t.quantized_bytes);
            if t.original_type.to_lowercase() == t.target_type.to_lowercase() {
                lines.push(format!(
                    "[{:4}/{:4}] {:<36} - [{shape_str}], type = {:>6}, size = {:8.3} MiB",
                    i + 1,
                    total,
                    t.name,
                    t.original_type.to_lowercase(),
                    orig_mib
                ));
            } else {
                lines.push(format!(
                    "[{:4}/{:4}] {:<36} - [{shape_str}], type = {:>6}, size = {:8.2} MiB -> {:8.2} MiB ({})",
                    i + 1,
                    total,
                    t.name,
                    t.original_type.to_lowercase(),
                    orig_mib,
                    quant_mib,
                    t.target_type.to_lowercase()
                ));
            }
        }
        let total_orig_mib = bytes_to_mib(self.total_original_bytes);
        let total_quant_mib = bytes_to_mib(self.total_quantized_bytes);
        let orig_bpw = if total_weights > 0 {
            (usize_to_f64(self.total_original_bytes) * BITS_PER_BYTE_F64)
                / usize_to_f64(total_weights)
        } else {
            0.0
        };
        lines.push(format!(
            "llama_model_quantize_impl: model size  = {total_orig_mib:8.2} MiB ({orig_bpw:.2} BPW)"
        ));
        lines.push(format!(
            "llama_model_quantize_impl: quant size  = {total_quant_mib:8.2} MiB ({:.2} BPW)",
            self.bits_per_weight
        ));
        lines.push(String::new());
        lines.join("\n")
    }
}

/// Description of a model tensor input for plan generation.
#[derive(Debug, Clone)]
pub struct TensorDesc {
    /// Tensor identifier name.
    pub name: String,
    /// Tensor shape dimensions.
    pub shape: Vec<usize>,
    /// Original GGUF data type.
    pub dtype: GgufTensorType,
}

/// Generate a synthetic 32-layer Llama model tensor list (291 tensors) matching `llama.cpp` test fixtures.
#[must_use]
pub fn synthetic_32_layer_tensors() -> Vec<TensorDesc> {
    let mut tensors = Vec::with_capacity(291);
    tensors.push(TensorDesc {
        name: "token_embd.weight".to_owned(),
        shape: vec![32000, 4096],
        dtype: GgufTensorType::F32,
    });
    for i in 0..32 {
        tensors.push(TensorDesc {
            name: format!("blk.{i}.attn_norm.weight"),
            shape: vec![4096],
            dtype: GgufTensorType::F32,
        });
        tensors.push(TensorDesc {
            name: format!("blk.{i}.attn_q.weight"),
            shape: vec![4096, 4096],
            dtype: GgufTensorType::F32,
        });
        tensors.push(TensorDesc {
            name: format!("blk.{i}.attn_k.weight"),
            shape: vec![4096, 4096],
            dtype: GgufTensorType::F32,
        });
        tensors.push(TensorDesc {
            name: format!("blk.{i}.attn_v.weight"),
            shape: vec![4096, 4096],
            dtype: GgufTensorType::F32,
        });
        tensors.push(TensorDesc {
            name: format!("blk.{i}.attn_output.weight"),
            shape: vec![4096, 4096],
            dtype: GgufTensorType::F32,
        });
        tensors.push(TensorDesc {
            name: format!("blk.{i}.ffn_norm.weight"),
            shape: vec![4096],
            dtype: GgufTensorType::F32,
        });
        tensors.push(TensorDesc {
            name: format!("blk.{i}.ffn_gate.weight"),
            shape: vec![11008, 4096],
            dtype: GgufTensorType::F32,
        });
        tensors.push(TensorDesc {
            name: format!("blk.{i}.ffn_up.weight"),
            shape: vec![11008, 4096],
            dtype: GgufTensorType::F32,
        });
        tensors.push(TensorDesc {
            name: format!("blk.{i}.ffn_down.weight"),
            shape: vec![4096, 11008],
            dtype: GgufTensorType::F32,
        });
    }
    tensors.push(TensorDesc {
        name: "output_norm.weight".to_owned(),
        shape: vec![4096],
        dtype: GgufTensorType::F32,
    });
    tensors.push(TensorDesc {
        name: "output.weight".to_owned(),
        shape: vec![32000, 4096],
        dtype: GgufTensorType::F32,
    });
    tensors
}

/// Compute a dry-run quantization plan for the provided tensor list.
///
/// # Errors
/// Returns [`QuantError`] if byte calculation fails for any tensor.
pub fn generate_dry_run_plan(
    tensors: &[TensorDesc],
    preset: Option<QuantMixPreset>,
    total_layers: usize,
    options: &QuantizePlanOptions,
) -> Result<QuantizePlan, QuantError> {
    let mut planned = Vec::with_capacity(tensors.len());
    let mut total_orig_bytes = 0usize;
    let mut total_quant_bytes = 0usize;
    let mut total_elements = 0usize;

    for t in tensors {
        let numel: usize = t.shape.iter().product();
        total_elements += numel;
        let orig_bytes = t
            .dtype
            .byte_len_for_numel(numel)
            .map_err(|e| QuantError::InvalidInput(e.to_string()))?;
        total_orig_bytes += orig_bytes;

        let target_type =
            resolve_target_tensor_type(&t.name, &t.shape, t.dtype, preset, total_layers, options);

        let quant_bytes = if target_type == t.dtype {
            orig_bytes
        } else {
            target_type
                .byte_len_for_numel(numel)
                .map_err(|e| QuantError::InvalidInput(e.to_string()))?
        };
        total_quant_bytes += quant_bytes;

        planned.push(PlannedTensor {
            name: t.name.clone(),
            original_type: format!("{:?}", t.dtype),
            target_type: format!("{target_type:?}"),
            shape: t.shape.clone(),
            original_bytes: orig_bytes,
            quantized_bytes: quant_bytes,
        });
    }

    let bpw = if total_elements > 0 {
        let total_bits = usize_to_f64(total_quant_bytes) * BITS_PER_BYTE_F64;
        total_bits / usize_to_f64(total_elements)
    } else {
        0.0
    };

    Ok(QuantizePlan {
        preset,
        tensors: planned,
        total_original_bytes: total_orig_bytes,
        total_quantized_bytes: total_quant_bytes,
        bits_per_weight: bpw,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_l174_a2_mxfp4_moe_alignment_dynamic_bpw_and_safe_layer_parse() -> Result<(), QuantError>
    {
        let rules = QuantMixPreset::Mxfp4Moe.rules();
        let all_roles = [
            TensorRole::TokenEmbd,
            TensorRole::AttentionQ,
            TensorRole::AttentionK,
            TensorRole::AttentionV,
            TensorRole::AttentionQkv,
            TensorRole::AttentionKvB,
            TensorRole::AttentionOutput,
            TensorRole::FfnUp,
            TensorRole::FfnGate,
            TensorRole::FfnDown,
            TensorRole::Output,
            TensorRole::Other,
        ];
        for role in all_roles {
            let from_rules = rules
                .iter()
                .find(|r| r.role == role && r.layers.matches(0, 32))
                .map_or_else(
                    || QuantMixPreset::Mxfp4Moe.default_gguf_type(),
                    TensorTypeRule::gguf_type,
                );
            let from_impl = llama_tensor_get_type_impl(
                QuantMixPreset::Mxfp4Moe,
                role,
                Some(0),
                32,
                false,
                1,
                false,
            );
            assert_eq!(from_rules, from_impl, "Mxfp4Moe mismatch on {role:?}");
        }
        assert_eq!(
            weight_scheme_to_gguf(WeightScheme::Mxfp4),
            GgufTensorType::Q4_0
        );

        let f32_plan = generate_dry_run_plan(
            &[TensorDesc {
                name: "blk.0.ffn_up.weight".to_owned(),
                shape: vec![32, 32],
                dtype: GgufTensorType::F32,
            }],
            Some(QuantMixPreset::Mxfp4Moe),
            1,
            &QuantizePlanOptions::default(),
        )?;
        assert!(f32_plan.format_report().contains("(32.00 BPW)"));

        let f16_plan = generate_dry_run_plan(
            &[TensorDesc {
                name: "blk.0.ffn_up.weight".to_owned(),
                shape: vec![32, 32],
                dtype: GgufTensorType::F16,
            }],
            Some(QuantMixPreset::Mxfp4Moe),
            1,
            &QuantizePlanOptions::default(),
        )?;
        assert!(f16_plan.format_report().contains("(16.00 BPW)"));

        assert_eq!(parse_layer_from_name("blk."), None);
        assert_eq!(parse_layer_from_name("layers."), None);
        assert_eq!(
            parse_layer_from_name("layers.12.self_attn.q_proj.weight"),
            Some(12)
        );
        Ok(())
    }
}
