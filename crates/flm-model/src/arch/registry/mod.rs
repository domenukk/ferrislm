//! Architecture adapter registry and discovery protocol.

mod unsupported;

use std::fmt;

use flm_common::{ArchId, ModelSpec};
use unsupported::{ARCH_ID_UNSUPPORTED, detect_unmatched_unsupported_feature};
pub(crate) use unsupported::{
    detect_active_loop_feature, detect_active_mhc_feature, detect_unsupported_activation,
};

use crate::arch::namer::TensorNamer;

/// String constant for Bailing architecture detection match.
pub const MATCH_BAILING: &str = "Bailing";

/// Error message constant for non-object JSON root.
pub const ERR_EXPECTED_JSON_OBJECT: &str = "Configuration root must be a JSON object";

/// Rejection reason string for missing Bailing architecture tag.
pub const REASON_MISSING_BAILING: &str = "Missing 'Bailing' in architectures array";

/// Confidence level of architecture detection.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Confidence {
    /// Adapter is highly confident (e.g. matched known architectures string).
    Exact,
    /// Adapter matched heuristically through structural properties.
    Heuristic,
}

/// Reason why an adapter rejected a config.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RejectReason {
    /// The architectures list didn't match.
    MismatchedArchitecture(String),
    /// A required configuration field is missing.
    MissingRequiredField(String),
    /// A configuration field is unsupported.
    UnsupportedField {
        /// Field name.
        field: String,
        /// Field value.
        value: String,
    },
    /// Other reasons.
    Custom(String),
}

/// Result of architecture detection.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Detection {
    /// Adapter claims it can handle this config.
    Claim(Confidence),
    /// Adapter explicitly rejects this config.
    Reject(RejectReason),
}

/// Errors raised during architecture resolution and processing.
#[derive(Debug, thiserror::Error, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum ArchError {
    /// No adapter matched the given configuration.
    #[error("Missing explicit architecture, and could not automatically map from metadata: {0:?}")]
    NoAdapterMatched(Vec<(ArchId, RejectReason)>),

    /// Multiple adapters claimed exact match.
    #[error("Missing explicit architecture, and multiple adapters claimed exact match: {0:?}")]
    MultipleExactMatches(Vec<ArchId>),

    /// Multiple adapters claimed heuristic match.
    #[error("Missing explicit architecture, and multiple adapters claimed heuristic match: {0:?}")]
    MultipleHeuristicMatches(Vec<ArchId>),

    /// An unsupported feature error within an adapter.
    #[error("Adapter '{arch}' found unsupported feature: {feature} = {value}")]
    UnsupportedFeature {
        /// Architecture ID.
        arch: ArchId,
        /// Feature name.
        feature: String,
        /// Feature value.
        value: String,
    },

    /// Parsing metadata failed.
    #[error("Adapter '{arch}' failed to process metadata: {err}")]
    ParseError {
        /// Architecture ID.
        arch: ArchId,
        /// Parsing error message.
        err: String,
    },

    /// An explicit architecture was requested but could not be resolved.
    #[error("Requested architecture '{requested}' not found, available: {available:?}")]
    ExplicitArchNotFound {
        /// Requested architecture name.
        requested: String,
        /// Available architectures.
        available: Vec<ArchId>,
    },

    /// An unknown GGUF architecture string was requested (`L144.A.1`).
    #[error(
        "Unknown GGUF general.architecture '{requested}', supported architectures: {supported:?}"
    )]
    UnknownGgufArchitecture {
        /// Requested architecture name.
        requested: String,
        /// Supported architectures list.
        supported: Vec<&'static str>,
    },
}

/// Field in [`flm_common::Dims`] targeted by a GGUF hyperparameter key (`L144.A.1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DimsField {
    /// Hidden dimension size ($d_{\text{model}}$).
    HiddenSize,
    /// Vocabulary size ($V$).
    VocabSize,
    /// Total number of hidden transformer layers ($N$).
    NumHiddenLayers,
    /// Maximum context length (`max_position_embeddings`).
    MaxPositionEmbeddings,
    /// Whether input embeddings and output projection are tied.
    TieWordEmbeddings,
}

/// Requirement mode and default value for a GGUF hyperparameter key (`L144.A.1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HparamRequirement {
    /// Key is mandatory; absence causes load failure.
    Required,
    /// Key is optional boolean (`0` = `false`, non-zero = `true`).
    OptionalFlag(u32),
    /// Key is optional unsigned integer with default value.
    OptionalUsize(usize),
}

/// Typed mapping between a GGUF `<arch>.*` hyperparameter key suffix and a [`DimsField`] (`L144.A.1`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GgufHparamKey {
    /// Key suffix after `<arch>.` (e.g. `embedding_length`, `block_count`, `context_length`).
    pub suffix: &'static str,
    /// Target [`DimsField`] in `Dims`.
    pub field: DimsField,
    /// Whether the key is required or optional with default.
    pub requirement: HparamRequirement,
}

impl GgufHparamKey {
    /// Construct a required hyperparameter key mapping.
    #[must_use]
    pub const fn required(suffix: &'static str, field: DimsField) -> Self {
        Self {
            suffix,
            field,
            requirement: HparamRequirement::Required,
        }
    }

    /// Construct an optional boolean hyperparameter key mapping with default value.
    #[must_use]
    pub const fn optional_bool(suffix: &'static str, field: DimsField, default_val: bool) -> Self {
        Self {
            suffix,
            field,
            requirement: HparamRequirement::OptionalFlag(if default_val { 1 } else { 0 }),
        }
    }

    /// Construct an optional usize hyperparameter key mapping with default value.
    #[must_use]
    pub const fn optional_usize(
        suffix: &'static str,
        field: DimsField,
        default_val: usize,
    ) -> Self {
        Self {
            suffix,
            field,
            requirement: HparamRequirement::OptionalUsize(default_val),
        }
    }

    /// Standard table of `<arch>.*` hyperparameter keys mapping to [`flm_common::Dims`] fields.
    #[must_use]
    pub const fn standard_dims_keys() -> &'static [Self] {
        const KEYS: &[GgufHparamKey] = &[
            GgufHparamKey::required("embedding_length", DimsField::HiddenSize),
            GgufHparamKey::required("block_count", DimsField::NumHiddenLayers),
            GgufHparamKey::required("context_length", DimsField::MaxPositionEmbeddings),
            GgufHparamKey::optional_usize("vocab_size", DimsField::VocabSize, 0),
            GgufHparamKey::optional_bool(
                "tie_word_embeddings",
                DimsField::TieWordEmbeddings,
                false,
            ),
        ];
        KEYS
    }
}

/// Architecture adapter interface.
pub trait Architecture: Send + Sync + fmt::Debug {
    /// Returns the unique ID for this architecture adapter.
    fn id(&self) -> ArchId;

    /// Detects confidence from configuration JSON value.
    fn detect(&self, config_json: &serde_json::Value) -> Detection;

    /// Parses configuration into a canonical `ModelSpec`.
    ///
    /// # Errors
    /// Returns an error if parsing spec fails or unsupported features are present.
    fn spec(&self, config_json: &serde_json::Value) -> Result<ModelSpec, ArchError>;

    /// Returns the tensor namer for this architecture adapter.
    fn namer(&self) -> &dyn TensorNamer;

    /// Returns the canonical GGUF architecture string (`general.architecture`, `L144.A.1`).
    fn gguf_arch(&self) -> &'static str {
        ArchRegistry::gguf_arch_for_id(self.id()).unwrap_or("")
    }
}

/// Architecture registry providing access to available models.
#[derive(Debug)]
pub struct ArchRegistry;

impl ArchRegistry {
    /// Returns all built-in core architecture adapters.
    #[must_use]
    pub const fn builtin() -> &'static [&'static dyn Architecture] {
        &[
            &crate::arch::bailing::adapter::BailingArch,
            &crate::arch::qwen::adapter::Qwen2Arch,
            &crate::arch::qwen::adapter::Qwen3Arch,
            &crate::arch::qwen::adapter::Qwen3MoeArch,
            &crate::arch::qwen::adapter::Qwen35MoeArch,
            &crate::arch::qwen::adapter::Qwen36_35BArch,
            &crate::arch::llama::adapter::LlamaArch,
            &crate::arch::llama::adapter::Llama4Arch,
            &crate::arch::llama::adapter::Lfm2MoeArch,
            &crate::arch::llama::adapter::Glm4MoeArch,
            &crate::arch::llama::adapter::MistralArch,
            &crate::arch::mixtral::adapter::MixtralArch,
            &crate::arch::deepseek::adapter::DeepSeekArch,
            &crate::arch::gemma::adapter::GemmaArch,
            &crate::arch::gemma::adapter::Gemma2Arch,
        ]
    }

    /// Returns all extended (`L137.G.1`) architecture family adapters: bidirectional encoders,
    /// cross-encoder rerankers, `BitNet` ternary models, dense/MoE families, and recurrent/hybrid SSMs.
    #[must_use]
    pub const fn extended_families() -> &'static [&'static dyn Architecture] {
        &[
            // Encoder & Reranker families (§7.1)
            &crate::arch::encoder::BertArch,
            &crate::arch::encoder::ModernBertArch,
            &crate::arch::encoder::NomicBertArch,
            &crate::arch::encoder::NomicBertMoeArch,
            &crate::arch::encoder::JinaBertV2Arch,
            &crate::arch::encoder::JinaBertV3Arch,
            &crate::arch::encoder::EuroBertArch,
            &crate::arch::encoder::NeoBertArch,
            &crate::arch::encoder::GemmaEmbeddingArch,
            &crate::arch::encoder::LlamaEmbedArch,
            &crate::arch::encoder::T5EncoderArch,
            // BitNet b1.58 ternary family (§3.4, §7.1)
            &crate::arch::bitnet::BitNetArch,
            // Dense & MoE families (§7.1)
            &crate::arch::families::Phi3Arch,
            &crate::arch::families::PhiMoeArch,
            &crate::arch::families::GraniteArch,
            &crate::arch::families::GraniteMoeArch,
            &crate::arch::families::GraniteHybridArch,
            &crate::arch::families::Olmo2Arch,
            &crate::arch::families::OlmoeArch,
            &crate::arch::families::SmolLm3Arch,
            &crate::arch::families::Exaone4Arch,
            &crate::arch::families::ExaoneMoeArch,
            &crate::arch::families::Glm4Arch,
            &crate::arch::families::Cohere2Arch,
            &crate::arch::families::Cohere2MoeArch,
            &crate::arch::families::Ernie45Arch,
            &crate::arch::families::Ernie45MoeArch,
            &crate::arch::families::MiniMaxM2Arch,
            &crate::arch::families::KimiK3Arch,
            &crate::arch::families::HunyuanMoeArch,
            &crate::arch::families::Mistral3Arch,
            &crate::arch::families::Mistral4Arch,
            &crate::arch::families::Dots1Arch,
            &crate::arch::families::SeedOssArch,
            &crate::arch::families::Plamo2Arch,
            // Recurrent & Hybrid SSM / Linear-Attention families (§7.2, §8.5)
            &crate::arch::families::Mamba2Arch,
            &crate::arch::families::JambaArch,
            &crate::arch::families::FalconH1Arch,
            &crate::arch::families::Rwkv6Arch,
            &crate::arch::families::Rwkv7Arch,
            &crate::arch::families::Qwen3NextArch,
            &crate::arch::families::KimiLinearArch,
            &crate::arch::families::Lfm2Arch,
            &crate::arch::gpt_oss::GptOssArch,
            // Looped transformer families (`Track L198.B`)
            &crate::arch::inkling::InklingLoopArch,
            &crate::arch::inkling::SenseNovaLoopArch,
            // Hybrid GatedDeltaNet + MLA/DSA families (`Track L201`)
            &crate::arch::gigachat4::GigaChat4Arch,
            // Late-2026 trending architectures (`Track L207.B` & `Track L208.C`)
            &crate::arch::qwen::adapter::Qwen4MoeArch,
            &crate::arch::minicpm5::MiniCpm5MoeArch,
            &crate::arch::ergo::ErgoArch,
            &crate::arch::lfm3::Lfm3Arch,
            &crate::arch::dec2026::AionArch,
            &crate::arch::dec2026::InfixArch,
            &crate::arch::dec2026::KolibriArch,
            &crate::arch::dec2026::OlmicroArch,
            &crate::arch::dec2026::FlungArch,
            &crate::arch::dec2026::NeoChatArch,
            &crate::arch::dec2026::Qwen3TtsArch,
            &crate::arch::dec2026::UltravoxArch,
            &crate::arch::dec2026::VarloopArch,
            &crate::arch::nanbeige::NanbeigeArch,
            &crate::arch::muse_glimmer::MuseGlimmerArch,
            &crate::arch::nemotron_h::NemotronHArch,
            &crate::arch::dory2::Dory2Arch,
        ]
    }

    /// Returns the complete list of all registered architecture adapters (`builtin()` + `extended_families()`).
    #[must_use]
    pub fn all_adapters() -> Vec<&'static dyn Architecture> {
        let builtin = Self::builtin();
        let extended = Self::extended_families();
        let mut all = Vec::with_capacity(builtin.len() + extended.len());
        all.extend_from_slice(builtin);
        all.extend_from_slice(extended);
        all
    }

    /// Resolves which `Architecture` adapter to use for a given configuration JSON value.
    ///
    /// If `requested_arch` is specified, it will ONLY attempt to find an adapter with that ID.
    /// If not specified, it asks all registered adapters (`builtin()` and `extended_families()`)
    /// to detect format and:
    /// - If exactly one returns `Confidence::Exact`, returns it.
    /// - If >1 exact match, returns `ArchError::MultipleExactMatches`.
    /// - If none return `Confidence::Exact`, but one returns `Confidence::Heuristic`, returns it.
    /// - If >1 heuristic matches, returns `ArchError::MultipleHeuristicMatches`.
    /// - If zero match, returns `ArchError::NoAdapterMatched` containing built-in rejection reasons.
    ///
    /// # Errors
    /// Returns an error if resolution fails.
    pub fn resolve(
        requested_arch: Option<&str>,
        config_json: &serde_json::Value,
    ) -> Result<&'static dyn Architecture, ArchError> {
        if let Some(requested) = requested_arch {
            for &arch in Self::builtin() {
                if matches_requested(arch.id(), requested) {
                    return Ok(arch);
                }
            }
            for &arch in Self::extended_families() {
                if matches_requested(arch.id(), requested) {
                    return Ok(arch);
                }
            }
            return Err(ArchError::ExplicitArchNotFound {
                requested: requested.to_owned(),
                available: Self::all_adapters()
                    .into_iter()
                    .map(Architecture::id)
                    .collect(),
            });
        }

        let mut exact = Vec::new();
        let mut heuristic = Vec::new();
        let mut builtin_rejections = Vec::with_capacity(Self::builtin().len());

        for &arch in Self::builtin() {
            match arch.detect(config_json) {
                Detection::Claim(Confidence::Exact) => exact.push(arch),
                Detection::Claim(Confidence::Heuristic) => heuristic.push(arch),
                Detection::Reject(reason) => builtin_rejections.push((arch.id(), reason)),
            }
        }
        for &arch in Self::extended_families() {
            match arch.detect(config_json) {
                Detection::Claim(Confidence::Exact) => exact.push(arch),
                Detection::Claim(Confidence::Heuristic) => heuristic.push(arch),
                Detection::Reject(_reason) => {}
            }
        }

        if exact.len() == 2
            && exact.iter().any(|a| a.id() == ArchId::MINICPM5_MOE)
            && exact.iter().any(|a| a.id() == ArchId::LLAMA)
        {
            exact.retain(|a| a.id() == ArchId::MINICPM5_MOE);
        }
        if exact.len() > 1 {
            return Err(ArchError::MultipleExactMatches(
                exact.into_iter().map(Architecture::id).collect(),
            ));
        }
        if let Some(&e) = exact.first() {
            return Ok(e);
        }
        if heuristic.len() > 1 {
            return Err(ArchError::MultipleHeuristicMatches(
                heuristic.into_iter().map(Architecture::id).collect(),
            ));
        }
        if let Some(&h) = heuristic.first() {
            return Ok(h);
        }

        if let Some((feature, value)) = detect_unmatched_unsupported_feature(config_json) {
            return Err(ArchError::UnsupportedFeature {
                arch: ARCH_ID_UNSUPPORTED,
                feature: feature.to_owned(),
                value,
            });
        }

        Err(ArchError::NoAdapterMatched(builtin_rejections))
    }

    /// Resolves which `Architecture` adapter to use from a provided list of adapters.
    ///
    /// Every adapter is polled to sniff the configuration JSON.
    ///
    /// # Errors
    /// Returns an error if resolution fails.
    pub fn resolve_with_adapters<'a>(
        requested_arch: Option<&str>,
        config_json: &serde_json::Value,
        adapters: &[&'a (dyn Architecture + 'a)],
    ) -> Result<&'a (dyn Architecture + 'a), ArchError> {
        if let Some(requested) = requested_arch {
            for &arch in adapters {
                if matches_requested(arch.id(), requested) {
                    return Ok(arch);
                }
            }
            return Err(ArchError::ExplicitArchNotFound {
                requested: requested.to_owned(),
                available: adapters.iter().map(|a| a.id()).collect(),
            });
        }

        let mut exact = Vec::new();
        let mut heuristic = Vec::new();
        let mut rejections = Vec::new();

        for &arch in adapters {
            match arch.detect(config_json) {
                Detection::Claim(Confidence::Exact) => exact.push(arch),
                Detection::Claim(Confidence::Heuristic) => heuristic.push(arch),
                Detection::Reject(reason) => rejections.push((arch.id(), reason)),
            }
        }

        if exact.len() == 2
            && exact.iter().any(|a| a.id() == ArchId::MINICPM5_MOE)
            && exact.iter().any(|a| a.id() == ArchId::LLAMA)
        {
            exact.retain(|a| a.id() == ArchId::MINICPM5_MOE);
        }
        if exact.len() > 1 {
            return Err(ArchError::MultipleExactMatches(
                exact.into_iter().map(Architecture::id).collect(),
            ));
        }
        if let Some(&e) = exact.first() {
            return Ok(e);
        }
        if heuristic.len() > 1 {
            return Err(ArchError::MultipleHeuristicMatches(
                heuristic.into_iter().map(Architecture::id).collect(),
            ));
        }
        if let Some(&h) = heuristic.first() {
            return Ok(h);
        }

        Err(ArchError::NoAdapterMatched(rejections))
    }

    /// Resolves an encoder or cross-encoder reranker architecture from `config_json` and builds a
    /// ready-to-run [`crate::modules::encoder::BidirectionalEncoderModel`].
    ///
    /// # Errors
    /// Returns [`ArchError`] if resolution or spec construction fails.
    pub fn build_encoder_for_config(
        requested_arch: Option<&str>,
        config_json: &serde_json::Value,
    ) -> Result<crate::modules::encoder::BidirectionalEncoderModel, ArchError> {
        let adapter = Self::resolve(requested_arch, config_json)?;
        crate::arch::encoder::build_encoder_model(adapter, config_json)
    }

    /// Resolves a recurrent or hybrid architecture from `config_json` and constructs its per-layer
    /// [`crate::modules::recurrent::RecurrentLayerState`] implementation (`KdaRecurrentState`,
    /// `Mamba2SsdState`, or `Rwkv7State`).
    ///
    /// # Errors
    /// Returns [`ArchError`] if resolution or spec construction fails.
    pub fn build_recurrent_state_for_config(
        requested_arch: Option<&str>,
        config_json: &serde_json::Value,
    ) -> Result<Box<dyn crate::modules::recurrent::RecurrentLayerState>, ArchError> {
        let adapter = Self::resolve(requested_arch, config_json)?;
        let spec = adapter.spec(config_json)?;
        let (num_heads, head_dim, d_state) = match spec
            .attn_cfgs
            .last()
            .or_else(|| spec.attn_cfgs.first())
        {
            Some(flm_common::AttentionSpec::Kda(kda)) => (kda.num_heads.get(), kda.head_dim, 16),
            Some(flm_common::AttentionSpec::Gqa(gqa)) => (gqa.q_heads.get(), gqa.head_dim, 16),
            Some(flm_common::AttentionSpec::Mla(mla)) => (mla.num_heads.get(), mla.v_head_dim, 16),
            Some(flm_common::AttentionSpec::Mamba2(m)) => {
                (m.num_heads.get(), m.head_dim, m.d_state)
            }
            Some(flm_common::AttentionSpec::Rwkv7(r)) => (r.num_heads.get(), r.head_dim, 16),
            None => (1, spec.dims.hidden_size.max(1), 16),
        };
        Ok(crate::modules::recurrent::build_recurrent_state_for_arch(
            adapter.id(),
            num_heads,
            head_dim,
            d_state,
        ))
    }

    /// Resolves a `BitNet` (`b1.58`) configuration and constructs a ternary [`crate::arch::bitnet::BitNetLinear`]
    /// projection with `sub_norm` activation scaling.
    ///
    /// # Errors
    /// Returns [`ArchError`] if the configuration is invalid or the ternary weights fail validation.
    pub fn build_bitnet_linear_for_config(
        config_json: &serde_json::Value,
        in_features: usize,
        out_features: usize,
        weights_f32: &[f32],
        sub_norm_weight: Vec<f32>,
        scheme: crate::arch::bitnet::BitNetTernaryScheme,
    ) -> Result<crate::arch::bitnet::BitNetLinear, ArchError> {
        const DEFAULT_BITNET_NORM_EPS: f32 = 1e-5_f32;
        let spec = crate::arch::bitnet::BitNetArch.spec(config_json)?;
        let norm_eps = if spec.norm.eps.is_finite() && spec.norm.eps > 0.0 {
            let converted =
                flm_common::sampling::f64_to_f32_lossy(spec.norm.eps, DEFAULT_BITNET_NORM_EPS);
            if converted > 0.0 {
                converted
            } else {
                DEFAULT_BITNET_NORM_EPS
            }
        } else {
            DEFAULT_BITNET_NORM_EPS
        };
        crate::arch::bitnet::BitNetLinear::quantize_from_f32(
            in_features,
            out_features,
            weights_f32,
            sub_norm_weight,
            norm_eps,
            scheme,
        )
        .map_err(|err| ArchError::ParseError {
            arch: crate::arch::bitnet::ARCH_ID_BITNET,
            err: err.to_string(),
        })
    }

    /// Table mapping each supported architecture to its primary GGUF string and aliases (`L144.A.1`).
    pub const GGUF_ARCH_TABLE: &'static [(&'static str, &'static str, &'static [&'static str])] = &[
        (
            "bailing",
            "bailing",
            &[
                "bailing",
                crate::arch::bailing::MODEL_TYPE_BAILING_HYBRID,
                crate::arch::bailing::MODEL_TYPE_BAILING_MOE_V3_VL,
            ],
        ),
        ("qwen2", "qwen2", &["qwen2", "qwen2.5", "qwen2_5"]),
        ("qwen3", "qwen3", &["qwen3"]),
        ("qwen3", "qwen35", &["qwen35", "qwen3.5", "qwen3_5"]),
        ("qwen3_moe", "qwen3_moe", &["qwen3_moe", "qwen2moe"]),
        ("qwen35_moe", "qwen35_moe", &["qwen35_moe", "qwen3_5_moe"]),
        ("qwen35_moe", "qwen35moe", &["qwen35moe"]),
        ("qwen36_35b", "qwen36_35b", &["qwen36_35b", "qwen3_6_35b"]),
        (
            "qwen4_moe",
            "qwen4_moe",
            &["qwen4_moe", "qwen4_moe_text", "qwen4moe"],
        ),
        (
            "minicpm5_moe",
            "minicpm5_moe",
            &["minicpm5_moe", "minicpm5-moe", "minicpm_moe"],
        ),
        ("ergo", "ergo", &["ergo"]),
        (
            "lfm3",
            "lfm3",
            &["lfm3", "lfm3_text", "lfm3_omni", "lfm3_audio", "lfm-3"],
        ),
        ("aion", "aion", &["aion", "aion_instruct"]),
        ("infix", "infix", &["infix", "infix_v1"]),
        ("kolibri", "kolibri", &["kolibri", "kolibri1_1"]),
        ("olmicro", "olmicro", &["olmicro"]),
        ("flung", "flung", &["flung"]),
        ("neo_chat", "neo_chat", &["neo_chat"]),
        ("qwen3_tts", "qwen3_tts", &["qwen3_tts"]),
        ("ultravox", "ultravox", &["ultravox"]),
        ("varloop", "varloop", &["varloop", "ouro", "huginn_raven"]),
        ("nanbeige", "nanbeige", &["nanbeige"]),
        (
            "muse_glimmer",
            "muse-glimmer",
            &["muse-glimmer", "muse_glimmer"],
        ),
        ("llama", "llama", &["llama", "llama3", "llama-3"]),
        ("llama", "idefics3", &["idefics3", "smolvlm", "smolvlm2"]),
        ("llama4", "llama4", &["llama4", "llama-4"]),
        ("nemotron_h", "nemotron", &["nemotron_h", "nemotron"]),
        ("nemotron_h", "nemotron_h_moe", &["nemotron_h_moe"]),
        ("dory2", "dory2", &["dory2"]),
        ("lfm2_moe", "lfm2_moe", &["lfm2_moe", "lfm2-moe"]),
        (
            crate::arch::inkling::MODEL_TYPE_INKLING2_LOOP,
            crate::arch::inkling::GGUF_ARCH_INKLING2_LOOP,
            &[
                crate::arch::inkling::MODEL_TYPE_INKLING2_LOOP,
                crate::arch::inkling::MODEL_TYPE_INKLING2_LOOP_TEXT,
            ],
        ),
        (
            crate::arch::inkling::MODEL_TYPE_SENSENOVA_LOOP,
            crate::arch::inkling::GGUF_ARCH_SENSENOVA_LOOP,
            &[crate::arch::inkling::MODEL_TYPE_SENSENOVA_LOOP],
        ),
        ("glm4_moe", "glm4_moe", &["glm4_moe", "glm-4.5-moe"]),
        ("mistral", "mistral", &["mistral"]),
        ("mixtral", "mixtral", &["mixtral"]),
        (
            "deepseek_v3",
            "deepseek2",
            &[
                "deepseek2",
                "deepseek",
                "deepseek3",
                "deepseek_v3",
                crate::arch::deepseek::MODEL_TYPE_GLM4_MOE_LITE,
                crate::arch::deepseek::MODEL_TYPE_GLM_MOE_DSA,
            ],
        ),
        ("gemma", "gemma", &["gemma"]),
        ("gemma2", "gemma2", &["gemma2"]),
        ("gemma2", "gemma3", &["gemma3", "gemma3n"]),
        (
            "gemma2",
            "gemma4",
            &["gemma4", "gemma4_unified", "gemma4_unified_text"],
        ),
        ("bert", "bert", &["bert"]),
        ("modern-bert", "modern_bert", &["modern_bert", "modernbert"]),
        ("nomic-bert", "nomic_bert", &["nomic_bert", "nomicbert"]),
        (
            "nomic-bert-moe",
            "nomic_bert_moe",
            &["nomic_bert_moe", "nomicbertmoe"],
        ),
        (
            "jina-bert-v2",
            "jina_bert_v2",
            &["jina_bert_v2", "jinabertv2"],
        ),
        (
            "jina-bert-v3",
            "jina_bert_v3",
            &["jina_bert_v3", "jinabertv3"],
        ),
        ("eurobert", "euro_bert", &["euro_bert", "eurobert"]),
        ("neo-bert", "neo_bert", &["neo_bert", "neobert"]),
        (
            "gemma-embedding",
            "gemma_embedding",
            &["gemma_embedding", "embeddinggemma"],
        ),
        (
            "llama-embed",
            "llama_embed",
            &["llama_embed", "llama_bidirec"],
        ),
        ("t5encoder", "t5", &["t5", "t5encoder"]),
        ("bitnet", "bitnet", &["bitnet", "bitnet-b1.58"]),
        ("phi3", "phi3", &["phi3", "phi-3", "phi4"]),
        ("phimoe", "phimoe", &["phimoe", "phi-moe"]),
        (
            "granite",
            "granite",
            &["granite", "granite_docling", "granite_docling_text"],
        ),
        ("granite-moe", "granitemoe", &["granitemoe", "granite_moe"]),
        ("granite-hybrid", "granite_hybrid", &["granite_hybrid"]),
        ("olmo2", "olmo2", &["olmo2"]),
        ("olmoe", "olmoe", &["olmoe"]),
        ("smollm3", "smollm3", &["smollm3"]),
        ("exaone4", "exaone", &["exaone", "exaone4"]),
        ("exaone-moe", "exaonemoe", &["exaonemoe", "exaone_moe"]),
        ("glm4", "glm4", &["glm4", "glm-4"]),
        ("cohere2", "cohere2", &["cohere2", "command-r"]),
        ("cohere2moe", "cohere2moe", &["cohere2moe"]),
        ("ernie4-5", "ernie45", &["ernie45", "ernie4-5"]),
        (
            "ernie4-5-moe",
            "ernie45moe",
            &["ernie45moe", "ernie4-5-moe"],
        ),
        ("minimax-m2", "minimax_m2", &["minimax_m2", "minimax"]),
        ("kimi-k3", "kimi_k3", &["kimi_k3", "kimi-k3", "kimi_k2"]),
        ("hunyuan-moe", "hunyuan_moe", &["hunyuan_moe", "hunyuan"]),
        ("mistral3", "mistral3", &["mistral3"]),
        ("mistral4", "mistral4", &["mistral4"]),
        ("dots1", "dots1", &["dots1"]),
        ("seed-oss", "seed_oss", &["seed_oss", "seed-oss"]),
        ("plamo2", "plamo2", &["plamo2"]),
        ("mamba2", "mamba2", &["mamba2"]),
        ("jamba", "jamba", &["jamba"]),
        ("falcon-h1", "falcon_h1", &["falcon_h1", "falconh1"]),
        ("rwkv6", "rwkv6", &["rwkv6"]),
        ("rwkv7", "rwkv7", &["rwkv7"]),
        ("qwen3next", "qwen3next", &["qwen3next"]),
        ("kimi-linear", "kimi_linear", &["kimi_linear", "kimilinear"]),
        (
            "lfm2",
            "lfm2",
            &["lfm2", "lfm2_vl", "lfm2vl", "lfm2.5", "lfm2_5"],
        ),
        ("gpt_oss", "gpt-oss", &["gpt_oss", "gpt-oss", "gptoss"]),
        (
            crate::arch::gigachat4::MODEL_TYPE_GIGACHAT4,
            crate::arch::gigachat4::MODEL_TYPE_GIGACHAT4,
            &[crate::arch::gigachat4::MODEL_TYPE_GIGACHAT4],
        ),
    ];

    /// Return the canonical primary GGUF architecture string for an [`ArchId`] (`L144.A.1`).
    #[must_use]
    pub fn gguf_arch_for_id(id: ArchId) -> Option<&'static str> {
        for &(arch_pattern, primary_gguf, _) in Self::GGUF_ARCH_TABLE {
            if matches_requested(id, arch_pattern) {
                return Some(primary_gguf);
            }
        }
        None
    }

    /// Return all supported GGUF architecture strings sorted and deduplicated (`L144.A.1`).
    #[must_use]
    pub fn supported_gguf_architectures() -> Vec<&'static str> {
        let mut list: Vec<&'static str> =
            Self::GGUF_ARCH_TABLE.iter().map(|&(_, p, _)| p).collect();
        list.sort_unstable();
        list.dedup();
        list
    }

    /// Resolve an [`Architecture`] adapter from a GGUF `general.architecture` string (`L144.A.1`).
    ///
    /// # Errors
    /// Returns [`ArchError::UnknownGgufArchitecture`] listing supported architectures if unknown.
    pub fn resolve_gguf(gguf_arch: &str) -> Result<&'static dyn Architecture, ArchError> {
        let norm = normalize_arch_token(gguf_arch);
        for &(arch_pattern, primary_gguf, aliases) in Self::GGUF_ARCH_TABLE {
            if primary_gguf.eq_ignore_ascii_case(gguf_arch)
                || aliases
                    .iter()
                    .any(|&a| a.eq_ignore_ascii_case(gguf_arch) || normalize_arch_token(a) == norm)
            {
                for &adapter in &Self::all_adapters() {
                    if matches_requested(adapter.id(), arch_pattern) {
                        return Ok(adapter);
                    }
                }
            }
        }
        Err(ArchError::UnknownGgufArchitecture {
            requested: gguf_arch.to_owned(),
            supported: Self::supported_gguf_architectures(),
        })
    }

    /// Return the typed hyperparameter keys mapping `<arch>.*` to [`DimsField`] (`L144.A.1`).
    #[must_use]
    pub const fn hparam_keys_for_arch(_arch: &str) -> &'static [GgufHparamKey] {
        GgufHparamKey::standard_dims_keys()
    }

    /// Extracts [`flm_common::Dims`] from GGUF metadata for an architecture using [`GgufHparamKey`] rows (`L144.A.1`).
    ///
    /// # Errors
    /// Returns [`ArchError::ParseError`] if any required key is missing or cannot be parsed.
    pub fn extract_dims_from_gguf_metadata(
        arch: &str,
        metadata: &std::collections::BTreeMap<String, flm_safetensors::GgufMetadataValue>,
    ) -> Result<flm_common::Dims, ArchError> {
        let arch_id = Self::resolve_gguf(arch).map_or(ArchId::LLAMA, Architecture::id);
        let keys = Self::hparam_keys_for_arch(arch);
        let mut hidden_size = None;
        let mut num_hidden_layers = None;
        let mut max_position_embeddings = None;
        let mut vocab_size = None;
        let mut tie_word_embeddings = false;

        for key_row in keys {
            let full_key = format!("{arch}.{}", key_row.suffix);
            let val_opt = metadata.get(&full_key);
            match (&key_row.requirement, val_opt) {
                (HparamRequirement::Required, None) => {
                    return Err(ArchError::ParseError {
                        arch: arch_id,
                        err: format!("Missing required GGUF hyperparameter key: '{full_key}'"),
                    });
                }
                (HparamRequirement::Required, Some(val)) => {
                    let num =
                        extract_u64_from_gguf_value(val).map_err(|e| ArchError::ParseError {
                            arch: arch_id,
                            err: format!("Invalid numeric value for '{full_key}': {e}"),
                        })?;
                    let num_usize = usize::try_from(num).map_err(|e| ArchError::ParseError {
                        arch: arch_id,
                        err: format!("Dimension value '{full_key}' out of range: {e}"),
                    })?;
                    match key_row.field {
                        DimsField::HiddenSize => hidden_size = Some(num_usize),
                        DimsField::NumHiddenLayers => num_hidden_layers = Some(num_usize),
                        DimsField::MaxPositionEmbeddings => {
                            max_position_embeddings = Some(num_usize);
                        }
                        DimsField::VocabSize => vocab_size = Some(num_usize),
                        DimsField::TieWordEmbeddings => tie_word_embeddings = num != 0,
                    }
                }
                (HparamRequirement::OptionalUsize(def), None) => match key_row.field {
                    DimsField::HiddenSize => {
                        if hidden_size.is_none() && *def > 0 {
                            hidden_size = Some(*def);
                        }
                    }
                    DimsField::NumHiddenLayers => {
                        if num_hidden_layers.is_none() && *def > 0 {
                            num_hidden_layers = Some(*def);
                        }
                    }
                    DimsField::MaxPositionEmbeddings => {
                        if max_position_embeddings.is_none() && *def > 0 {
                            max_position_embeddings = Some(*def);
                        }
                    }
                    DimsField::VocabSize => {
                        if vocab_size.is_none() && *def > 0 {
                            vocab_size = Some(*def);
                        }
                    }
                    DimsField::TieWordEmbeddings => {}
                },
                (HparamRequirement::OptionalUsize(_), Some(val)) => {
                    let num =
                        extract_u64_from_gguf_value(val).map_err(|e| ArchError::ParseError {
                            arch: arch_id,
                            err: format!("Invalid numeric value for '{full_key}': {e}"),
                        })?;
                    let num_usize = usize::try_from(num).map_err(|e| ArchError::ParseError {
                        arch: arch_id,
                        err: format!("Dimension value '{full_key}' out of range: {e}"),
                    })?;
                    match key_row.field {
                        DimsField::HiddenSize => hidden_size = Some(num_usize),
                        DimsField::NumHiddenLayers => num_hidden_layers = Some(num_usize),
                        DimsField::MaxPositionEmbeddings => {
                            max_position_embeddings = Some(num_usize);
                        }
                        DimsField::VocabSize => vocab_size = Some(num_usize),
                        DimsField::TieWordEmbeddings => tie_word_embeddings = num != 0,
                    }
                }
                (HparamRequirement::OptionalFlag(def_flag), None) => {
                    if key_row.field == DimsField::TieWordEmbeddings {
                        tie_word_embeddings = *def_flag != 0;
                    }
                }
                (HparamRequirement::OptionalFlag(_), Some(val)) => {
                    if key_row.field == DimsField::TieWordEmbeddings {
                        tie_word_embeddings = extract_bool_from_gguf_value(val);
                    }
                }
            }
        }

        let resolved_vocab = if let Some(v) = vocab_size.filter(|&v| v > 0) {
            v
        } else if let Some(flm_safetensors::GgufMetadataValue::StringArray(tokens)) =
            metadata.get("tokenizer.ggml.tokens")
        {
            tokens.len()
        } else if let Some(val) = metadata.get("general.vocab_size") {
            let num = extract_u64_from_gguf_value(val).map_err(|e| ArchError::ParseError {
                arch: arch_id,
                err: format!("Invalid general.vocab_size: {e}"),
            })?;
            usize::try_from(num).map_err(|e| ArchError::ParseError {
                arch: arch_id,
                err: format!("Dimension value 'general.vocab_size' out of range: {e}"),
            })?
        } else {
            return Err(ArchError::ParseError {
                arch: arch_id,
                err: format!(
                    "Could not resolve vocab_size from '{arch}.vocab_size' or 'tokenizer.ggml.tokens'"
                ),
            });
        };

        Ok(flm_common::Dims {
            hidden_size: hidden_size.ok_or_else(|| ArchError::ParseError {
                arch: arch_id,
                err: format!("Missing required hidden_size for {arch}"),
            })?,
            vocab_size: resolved_vocab,
            num_hidden_layers: num_hidden_layers.ok_or_else(|| ArchError::ParseError {
                arch: arch_id,
                err: format!("Missing required num_hidden_layers for {arch}"),
            })?,
            max_position_embeddings: max_position_embeddings.ok_or_else(|| {
                ArchError::ParseError {
                    arch: arch_id,
                    err: format!("Missing required max_position_embeddings for {arch}"),
                }
            })?,
            tie_word_embeddings,
        })
    }
}

fn extract_u64_from_gguf_value(val: &flm_safetensors::GgufMetadataValue) -> Result<u64, String> {
    match val {
        flm_safetensors::GgufMetadataValue::U32(v) => Ok(u64::from(*v)),
        flm_safetensors::GgufMetadataValue::U64(v) => Ok(*v),
        flm_safetensors::GgufMetadataValue::I32(v) if *v >= 0 => {
            u64::try_from(*v).map_err(|e| e.to_string())
        }
        other => Err(format!("expected integer metadata value, got {other:?}")),
    }
}

fn extract_bool_from_gguf_value(val: &flm_safetensors::GgufMetadataValue) -> bool {
    match val {
        flm_safetensors::GgufMetadataValue::U32(v) => *v != 0,
        flm_safetensors::GgufMetadataValue::I32(v) => *v != 0,
        flm_safetensors::GgufMetadataValue::U64(v) => *v != 0,
        flm_safetensors::GgufMetadataValue::String(s) => s.eq_ignore_ascii_case("true") || s == "1",
        _ => false,
    }
}

fn normalize_arch_token(s: &str) -> String {
    s.trim().to_ascii_lowercase().replace('-', "_")
}

fn matches_requested(arch_id: ArchId, requested: &str) -> bool {
    if arch_id.as_str().eq_ignore_ascii_case(requested) {
        return true;
    }
    if normalize_arch_token(arch_id.as_str()) == normalize_arch_token(requested) {
        return true;
    }
    match arch_id.as_str() {
        "llama4" => matches!(requested, "llama4" | "llama-4" | "llama_4"),
        "nemotron_h" => matches!(requested, "nemotron_h" | "nemotron-h"),
        "lfm2_moe" => matches!(requested, "lfm2_moe" | "lfm2-moe"),
        "lfm2" => matches!(
            requested,
            "lfm2" | "lfm-2" | "lfm2_vl" | "lfm2vl" | "lfm2.5" | "lfm2_5"
        ),
        "gpt_oss" => matches!(requested, "gpt_oss" | "gpt-oss" | "gptoss"),
        "glm4_moe" => matches!(
            requested,
            "glm4_moe" | "glm4-moe" | "glm-4.5-moe" | "glm4_5_moe"
        ),
        "modern-bert" => matches!(requested, "modern-bert" | "modern_bert" | "modernbert"),
        "nomic-bert" => matches!(requested, "nomic-bert" | "nomic_bert" | "nomicbert"),
        "nomic-bert-moe" => matches!(
            requested,
            "nomic-bert-moe" | "nomic_bert_moe" | "nomicbertmoe"
        ),
        "jina-bert-v2" => matches!(
            requested,
            "jina-bert-v2" | "jina_bert_v2" | "jinabertv2" | "jina-bert"
        ),
        "jina-bert-v3" => matches!(requested, "jina-bert-v3" | "jina_bert_v3" | "jinabertv3"),
        "eurobert" => matches!(requested, "eurobert" | "euro_bert" | "euro-bert"),
        "neo-bert" => matches!(requested, "neo-bert" | "neo_bert" | "neobert"),
        "gemma-embedding" => matches!(
            requested,
            "gemma-embedding" | "gemma_embedding" | "embeddinggemma"
        ),
        "llama-embed" => matches!(
            requested,
            "llama-embed" | "llama_embed" | "llama_bidirec" | "nv_embed"
        ),
        "t5encoder" => matches!(requested, "t5encoder" | "t5_encoder" | "t5-encoder" | "t5"),
        "bitnet" => matches!(requested, "bitnet" | "bitnet-b1.58" | "bitnet_b158"),
        "phi3" => matches!(requested, "phi3" | "phi-3" | "phi4" | "phi-4"),
        "phimoe" => matches!(requested, "phimoe" | "phi-moe" | "phi_moe"),
        "granite" => matches!(
            requested,
            "granite" | "granite_docling" | "granite-docling" | "granite_docling_text"
        ),
        "granite-moe" => matches!(
            requested,
            "granite-moe" | "granite_moe" | "granitemoe" | "granitemoeshared"
        ),
        "granite-hybrid" => matches!(
            requested,
            "granite-hybrid" | "granite_hybrid" | "granitemoehybrid"
        ),
        "cohere2" => matches!(requested, "cohere2" | "cohere-2" | "cohere" | "command-r"),
        "cohere2moe" => matches!(
            requested,
            "cohere2moe" | "cohere2_moe" | "cohere2-moe" | "cohere-moe"
        ),
        "ernie4-5" => matches!(requested, "ernie4-5" | "ernie4_5" | "ernie-4.5"),
        "ernie4-5-moe" => matches!(requested, "ernie4-5-moe" | "ernie4_5_moe" | "ernie-4.5-moe"),
        "minimax-m2" => matches!(
            requested,
            "minimax-m2" | "minimax_m2" | "minimax" | "minimax_text_01"
        ),
        "kimi-k3" => matches!(requested, "kimi-k3" | "kimi_k3" | "kimi-k2" | "kimi_k2"),
        "hunyuan-moe" => matches!(requested, "hunyuan-moe" | "hunyuan_moe" | "hunyuan_v1_moe"),
        "qwen3next" => matches!(requested, "qwen3next" | "qwen3_next" | "qwen3-next"),
        "kimi-linear" => matches!(requested, "kimi-linear" | "kimi_linear" | "kimilinear"),
        "falcon-h1" => matches!(
            requested,
            "falcon-h1" | "falcon_h1" | "falconh1" | "falcon_mamba"
        ),
        "rwkv7" => matches!(requested, "rwkv7" | "rwkv-7" | "arwkv7" | "goose"),
        _ => match arch_id {
            ArchId::BAILING => {
                requested == "bailing"
                    || requested == crate::arch::bailing::MODEL_TYPE_BAILING_HYBRID
                    || requested == crate::arch::bailing::MODEL_TYPE_BAILING_MOE_V3_VL
            }
            ArchId::LLAMA => matches!(requested, "llama" | "idefics3" | "smolvlm" | "smolvlm2"),
            ArchId::MISTRAL => requested == "mistral",
            ArchId::QWEN2 => {
                requested == "qwen2" || requested == "qwen2.5" || requested == "qwen2_5"
            }
            ArchId::QWEN3 => {
                requested == "qwen3"
                    || requested == "qwen35"
                    || requested == "qwen3_5"
                    || requested == "qwen3.5"
            }
            ArchId::QWEN3_MOE => requested == "qwen3_moe" || requested == "qwen3-moe",
            ArchId::QWEN35_MOE => {
                requested == "qwen3_5_moe"
                    || requested == "qwen3.5_moe"
                    || requested == "qwen35_moe"
                    || requested == "qwen35moe"
            }
            ArchId::QWEN36_35B => {
                requested == "qwen3_6_35b"
                    || requested == "qwen3.6_35b"
                    || requested == "qwen36_35b"
            }
            ArchId::QWEN4_MOE => {
                requested == "qwen4_moe"
                    || requested == "qwen4-moe"
                    || requested == "qwen4_moe_text"
                    || requested == "qwen4moe"
            }
            ArchId::MINICPM5_MOE => {
                requested == "minicpm5_moe"
                    || requested == "minicpm5-moe"
                    || requested == "minicpm_moe"
            }
            ArchId::ERGO => requested == "ergo",
            ArchId::LFM3 => {
                requested == "lfm3"
                    || requested == "lfm-3"
                    || requested == "lfm3_text"
                    || requested == "lfm3_omni"
                    || requested == "lfm3_audio"
            }
            ArchId::AION => matches!(requested, "aion" | "aion_instruct" | "aion-instruct"),
            ArchId::INFIX => matches!(requested, "infix" | "infix_v1" | "infix-v1"),
            ArchId::KOLIBRI => matches!(requested, "kolibri" | "kolibri1_1" | "kolibri-1.1"),
            ArchId::OLMICRO => requested == "olmicro",
            ArchId::FLUNG => requested == "flung",
            ArchId::NEO_CHAT => matches!(requested, "neo_chat" | "neo-chat"),
            ArchId::QWEN3_TTS => matches!(requested, "qwen3_tts" | "qwen3-tts"),
            ArchId::ULTRAVOX => requested == "ultravox",
            ArchId::VARLOOP => matches!(
                requested,
                "varloop" | "ouro" | "huginn" | "huginn_raven" | "huginn-raven"
            ),
            ArchId::MIXTRAL => requested == "mixtral",
            ArchId::DEEPSEEK_V3 => {
                requested == "deepseek"
                    || requested == "deepseek_v3"
                    || requested == "deepseek_v2"
                    || requested == crate::arch::deepseek::MODEL_TYPE_GLM4_MOE_LITE
                    || requested == crate::arch::deepseek::MODEL_TYPE_GLM_MOE_DSA
                    || requested == crate::arch::deepseek::MODEL_TYPE_GLM5_NEXT
                    || requested == crate::arch::deepseek::MODEL_TYPE_GLM5_NEXT_TEXT
            }
            ArchId::GEMMA => requested == "gemma",
            ArchId::GEMMA2 => {
                requested == "gemma2"
                    || requested == "gemma_2"
                    || requested == "gemma3"
                    || requested == "gemma_3"
                    || requested == "gemma3n"
                    || requested == "gemma4"
                    || requested == "gemma_4"
                    || requested == "gemma4_unified"
                    || requested == "gemma4_unified_text"
            }
            _ => false,
        },
    }
}
