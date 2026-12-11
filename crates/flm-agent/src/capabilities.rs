#![forbid(unsafe_code)]
//! Heterogeneous model capabilities, capability gap negotiation, and backend identifiers.
//!
//! Replaces the legacy four-boolean `BackendCaps` with negotiated capability descriptors
//! per TODO L28.20 and `docs/agent_core.md` §5.

use std::{fmt, str::FromStr};

use serde::{Deserialize, Serialize};

use crate::{
    backend::{BackendCaps, ExecutionPath},
    types::TokenCount,
};

/// Wire format for transmitting tool calls to/from the model.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum ToolWireFormat {
    /// XML tags (`<tool_call>...</tool_call>`).
    #[default]
    XmlTags,
    /// JSON Schema function definitions.
    JsonSchema,
    /// OpenAI-compatible tools wire format.
    OpenAi,
    /// Anthropic tool use wire format.
    Anthropic,
}

impl ToolWireFormat {
    /// Static string identifier for wire format.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::XmlTags => "xml_tags",
            Self::JsonSchema => "json_schema",
            Self::OpenAi => "openai",
            Self::Anthropic => "anthropic",
        }
    }
}

/// Tool calling support classification for a model backend.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum ToolCallingStyle {
    /// Native structured tool calling supported by model weights/API.
    #[default]
    Native,
    /// Tool calling supported via prompt instructions and streaming response parser.
    PromptedParser,
    /// Model does not support tool calling.
    None,
}

impl ToolCallingStyle {
    /// Returns `true` if tool calling is supported in any form.
    #[must_use]
    pub const fn is_supported(self) -> bool {
        !matches!(self, Self::None)
    }

    /// Returns `true` if tool calling is native.
    #[must_use]
    pub const fn is_native(self) -> bool {
        matches!(self, Self::Native)
    }

    /// Returns `true` if tool calling requires prompted parsing.
    #[must_use]
    pub const fn is_prompted(self) -> bool {
        matches!(self, Self::PromptedParser)
    }

    /// Static string identifier.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Native => "native",
            Self::PromptedParser => "prompted_parser",
            Self::None => "none",
        }
    }
}

/// Reasoning and chain-of-thought channel support.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum ReasoningSupport {
    /// Separate streaming channel or reasoning delta field.
    #[default]
    SeparateChannel,
    /// Inline tags inside the content stream (e.g. `<think>...</think>`).
    InlineTagged,
    /// Model does not emit reasoning chains.
    None,
}

impl ReasoningSupport {
    /// Returns `true` if reasoning is supported in any channel.
    #[must_use]
    pub const fn is_supported(self) -> bool {
        !matches!(self, Self::None)
    }

    /// Static string identifier.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::SeparateChannel => "separate_channel",
            Self::InlineTagged => "inline_tagged",
            Self::None => "none",
        }
    }
}

/// Constrained grammar and schema decoding support.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum GrammarSupport {
    /// No constrained decoding support.
    #[default]
    None,
    /// JSON Schema / JSON Object constrained decoding.
    JsonSchema,
    /// Regular expression constrained decoding.
    Regex,
    /// Full context-free grammar constrained decoding (GBNF / Lark).
    FullGrammar,
}

impl GrammarSupport {
    /// Returns `true` if constrained decoding is supported.
    #[must_use]
    pub const fn is_supported(self) -> bool {
        !matches!(self, Self::None)
    }

    /// Static string identifier.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::JsonSchema => "json_schema",
            Self::Regex => "regex",
            Self::FullGrammar => "full_grammar",
        }
    }
}

/// Recurrent state or KV cache session reuse support.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum SessionReuseSupport {
    /// Stateful prefix cache / recurrent anchor reuse.
    #[default]
    PrefixCache,
    /// Stateless HTTP API without session reuse.
    None,
}

impl SessionReuseSupport {
    /// Returns `true` if session prefix cache reuse is supported.
    #[must_use]
    pub const fn is_supported(self) -> bool {
        matches!(self, Self::PrefixCache)
    }

    /// Static string identifier.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::PrefixCache => "prefix_cache",
            Self::None => "none",
        }
    }
}

/// Cost accounting model for inference execution.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum CostModel {
    /// Free execution on local hardware or unbilled mock.
    #[default]
    Free,
    /// Pay-per-token pricing model.
    PerToken {
        /// Cost per million input tokens in microcents (1/100th of a cent).
        input_microcents: u64,
        /// Cost per million output tokens in microcents (1/100th of a cent).
        output_microcents: u64,
        /// Currency code (e.g. "USD").
        currency: String,
    },
}

impl CostModel {
    /// Returns `true` if execution is zero-cost.
    #[must_use]
    pub const fn is_free(&self) -> bool {
        matches!(self, Self::Free)
    }
}

/// Bitmask representation of multimodal input/output capabilities.
///
/// Internally stored as a `u8` to avoid struct excessive booleans.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize, Default,
)]
pub struct ModalitySet(u8);

impl ModalitySet {
    /// Bit flag: Text modality (input & output).
    pub const TEXT: u8 = 1 << 0;
    /// Bit flag: Image input vision understanding.
    pub const IMAGE_IN: u8 = 1 << 1;
    /// Bit flag: Audio input speech recognition.
    pub const AUDIO_IN: u8 = 1 << 2;
    /// Bit flag: Image generation output.
    pub const IMAGE_OUT: u8 = 1 << 3;
    /// Bit flag: Audio / speech synthesis output.
    pub const AUDIO_OUT: u8 = 1 << 4;

    /// Creates an empty modality set.
    #[must_use]
    pub const fn empty() -> Self {
        Self(0)
    }

    /// Creates a modality set from raw bit flags.
    #[must_use]
    pub const fn from_bits(bits: u8) -> Self {
        Self(bits)
    }

    /// Returns the underlying bitmask integer.
    #[must_use]
    pub const fn bits(self) -> u8 {
        self.0
    }

    /// Standard text-only modality.
    #[must_use]
    pub const fn text_only() -> Self {
        Self(Self::TEXT)
    }

    /// Vision and text multimodal input.
    #[must_use]
    pub const fn vision_and_text() -> Self {
        Self(Self::TEXT | Self::IMAGE_IN)
    }

    /// All multimodal capabilities enabled.
    #[must_use]
    pub const fn multimodal_all() -> Self {
        Self(Self::TEXT | Self::IMAGE_IN | Self::AUDIO_IN | Self::IMAGE_OUT | Self::AUDIO_OUT)
    }

    /// Returns `true` if text modality is supported.
    #[must_use]
    pub const fn contains_text(self) -> bool {
        (self.0 & Self::TEXT) != 0
    }

    /// Returns `true` if image input is supported.
    #[must_use]
    pub const fn contains_image_in(self) -> bool {
        (self.0 & Self::IMAGE_IN) != 0
    }

    /// Returns `true` if audio input is supported.
    #[must_use]
    pub const fn contains_audio_in(self) -> bool {
        (self.0 & Self::AUDIO_IN) != 0
    }

    /// Returns `true` if image output is supported.
    #[must_use]
    pub const fn contains_image_out(self) -> bool {
        (self.0 & Self::IMAGE_OUT) != 0
    }

    /// Returns `true` if audio output is supported.
    #[must_use]
    pub const fn contains_audio_out(self) -> bool {
        (self.0 & Self::AUDIO_OUT) != 0
    }

    /// Returns `true` if `self` contains all modalities present in `required`.
    #[must_use]
    pub const fn contains(self, required: Self) -> bool {
        (self.0 & required.0) == required.0
    }

    /// Returns the union of two modality sets.
    #[must_use]
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    /// Returns the intersection of two modality sets.
    #[must_use]
    pub const fn intersection(self, other: Self) -> Self {
        Self(self.0 & other.0)
    }

    /// Returns `true` if no modalities are set.
    #[must_use]
    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }
}

/// Comprehensive capability profile for an inference model backend.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelCapabilities {
    /// Structured or prompted tool calling style.
    pub tool_calling: ToolCallingStyle,
    /// Chain-of-thought reasoning support.
    pub reasoning: ReasoningSupport,
    /// Multimodal input and output capabilities.
    pub modalities: ModalitySet,
    /// Grammar-constrained decoding support.
    pub constrained_decoding: GrammarSupport,
    /// Prefix cache and recurrent session reuse support.
    pub session_reuse: SessionReuseSupport,
    /// Maximum context window in tokens.
    pub max_context: TokenCount,
    /// Maximum generation output tokens ceiling.
    pub max_output: TokenCount,
    /// Maximum concurrent generation requests.
    pub max_concurrent_runs: usize,
    /// Pricing and cost model.
    pub cost: CostModel,
}

impl ModelCapabilities {
    /// Returns `true` if reasoning output is supported.
    #[must_use]
    pub const fn supports_reasoning(&self) -> bool {
        self.reasoning.is_supported()
    }

    /// Returns `true` if tool calling is supported.
    #[must_use]
    pub const fn supports_tools(&self) -> bool {
        self.tool_calling.is_supported()
    }

    /// Returns `true` if native tool calling is supported.
    #[must_use]
    pub const fn supports_native_tools(&self) -> bool {
        self.tool_calling.is_native()
    }

    /// Returns `true` if prompted tool parsing is required.
    #[must_use]
    pub const fn supports_prompted_tools(&self) -> bool {
        self.tool_calling.is_prompted()
    }

    /// Returns `true` if grammar constrained decoding is supported.
    #[must_use]
    pub const fn supports_constrained_decoding(&self) -> bool {
        self.constrained_decoding.is_supported()
    }

    /// Returns `true` if session reuse is supported.
    #[must_use]
    pub const fn supports_session_reuse(&self) -> bool {
        self.session_reuse.is_supported()
    }

    /// Default capability profile for on-device local models.
    #[must_use]
    pub const fn local_default(max_context: TokenCount) -> Self {
        Self {
            tool_calling: ToolCallingStyle::Native,
            reasoning: ReasoningSupport::SeparateChannel,
            modalities: ModalitySet::text_only(),
            constrained_decoding: GrammarSupport::None,
            session_reuse: SessionReuseSupport::PrefixCache,
            max_context,
            max_output: TokenCount::new(4096),
            max_concurrent_runs: 1,
            cost: CostModel::Free,
        }
    }

    /// Default capability profile for remote API models.
    #[must_use]
    pub fn remote_default(max_context: TokenCount) -> Self {
        Self {
            tool_calling: ToolCallingStyle::Native,
            reasoning: ReasoningSupport::None,
            modalities: ModalitySet::vision_and_text(),
            constrained_decoding: GrammarSupport::JsonSchema,
            session_reuse: SessionReuseSupport::None,
            max_context,
            max_output: TokenCount::new(8192),
            max_concurrent_runs: 8,
            cost: CostModel::PerToken {
                input_microcents: 300,
                output_microcents: 1500,
                currency: "USD".to_owned(),
            },
        }
    }

    /// Default capability profile for deterministic mock backends.
    #[must_use]
    pub const fn mock_default() -> Self {
        Self {
            tool_calling: ToolCallingStyle::Native,
            reasoning: ReasoningSupport::SeparateChannel,
            modalities: ModalitySet::multimodal_all(),
            constrained_decoding: GrammarSupport::FullGrammar,
            session_reuse: SessionReuseSupport::PrefixCache,
            max_context: TokenCount::new(8192),
            max_output: TokenCount::new(2048),
            max_concurrent_runs: 4,
            cost: CostModel::Free,
        }
    }
}

impl Default for ModelCapabilities {
    fn default() -> Self {
        Self::mock_default()
    }
}

impl ModelCapabilities {
    /// Converts this capability profile into legacy [`BackendCaps`].
    #[must_use]
    pub const fn to_backend_caps(&self, execution_path: ExecutionPath) -> BackendCaps {
        BackendCaps {
            supports_reasoning: self.supports_reasoning(),
            supports_tools: self.supports_tools(),
            max_context_length: self.max_context,
            execution_path,
        }
    }
}

impl From<&BackendCaps> for ModelCapabilities {
    fn from(caps: &BackendCaps) -> Self {
        Self {
            tool_calling: if caps.supports_tools {
                ToolCallingStyle::Native
            } else {
                ToolCallingStyle::None
            },
            reasoning: if caps.supports_reasoning {
                ReasoningSupport::SeparateChannel
            } else {
                ReasoningSupport::None
            },
            modalities: ModalitySet::text_only(),
            constrained_decoding: GrammarSupport::None,
            session_reuse: SessionReuseSupport::PrefixCache,
            max_context: caps.max_context_length,
            max_output: TokenCount::new(4096),
            max_concurrent_runs: 1,
            cost: CostModel::Free,
        }
    }
}

impl From<BackendCaps> for ModelCapabilities {
    fn from(caps: BackendCaps) -> Self {
        Self::from(&caps)
    }
}

/// Strongly typed identifier for an inference backend adapter.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct BackendId(String);

impl BackendId {
    /// Built-in local backend identifier.
    pub const LOCAL: &'static str = "local";
    /// Built-in remote backend identifier prefix.
    pub const REMOTE: &'static str = "remote";
    /// Built-in mock backend identifier.
    pub const MOCK: &'static str = "mock";

    /// Local backend identifier.
    #[must_use]
    pub fn local() -> Self {
        Self(Self::LOCAL.to_owned())
    }

    /// Remote backend identifier with provider name.
    #[must_use]
    pub fn remote(id: impl Into<String>) -> Self {
        Self(id.into())
    }

    /// In-memory mock backend identifier.
    #[must_use]
    pub fn mock() -> Self {
        Self(Self::MOCK.to_owned())
    }

    /// String slice representation.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }

    /// Returns `true` if this backend is local on-device.
    #[must_use]
    pub fn is_local(&self) -> bool {
        self.0 == Self::LOCAL
    }

    /// Returns `true` if this backend is a mock.
    #[must_use]
    pub fn is_mock(&self) -> bool {
        self.0 == Self::MOCK
    }
}

impl fmt::Display for BackendId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl From<&str> for BackendId {
    fn from(s: &str) -> Self {
        Self(s.to_owned())
    }
}

impl From<String> for BackendId {
    fn from(s: String) -> Self {
        Self(s)
    }
}

impl FromStr for BackendId {
    type Err = std::convert::Infallible;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Ok(Self(s.to_owned()))
    }
}

/// Identifies a specific model bound to a backend.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct ModelRef {
    /// Backend hosting the model.
    pub backend: BackendId,
    /// Model name or path identifier.
    pub model: String,
}

impl ModelRef {
    /// Creates a local model reference.
    #[must_use]
    pub fn local(model: impl Into<String>) -> Self {
        Self {
            backend: BackendId::local(),
            model: model.into(),
        }
    }

    /// Creates a remote API model reference.
    #[must_use]
    pub fn remote(backend: impl Into<String>, model: impl Into<String>) -> Self {
        Self {
            backend: BackendId::remote(backend),
            model: model.into(),
        }
    }

    /// Creates a mock model reference.
    #[must_use]
    pub fn mock(model: impl Into<String>) -> Self {
        Self {
            backend: BackendId::mock(),
            model: model.into(),
        }
    }

    /// Formats the model reference as `backend:model`.
    #[must_use]
    pub fn as_str(&self) -> String {
        format!("{}:{}", self.backend.as_str(), self.model)
    }
}

impl fmt::Display for ModelRef {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}:{}", self.backend, self.model)
    }
}

impl FromStr for ModelRef {
    type Err = CapabilityError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        if let Some((backend, model)) = s.split_once(':') {
            Ok(Self {
                backend: BackendId(backend.to_owned()),
                model: model.to_owned(),
            })
        } else {
            Ok(Self::local(s))
        }
    }
}

/// User-visible badge describing an active capability gap or adapter configuration.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CapabilityBadge {
    /// Tools executed via prompted XML/JSON parsing rather than native function calling.
    ToolsViaPrompt,
    /// Separate reasoning channel active.
    SeparateReasoning,
    /// Constrained JSON decoding active.
    ConstrainedDecoding,
    /// Session prefix cache active.
    SessionPrefixCache,
    /// Local resident weights execution.
    LocalResident,
    /// Remote cloud API execution.
    RemoteApi,
    /// Vision multimodal understanding active.
    VisionMultimodal,
}

impl CapabilityBadge {
    /// Static string identifier.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ToolsViaPrompt => "tools_via_prompt",
            Self::SeparateReasoning => "separate_reasoning",
            Self::ConstrainedDecoding => "constrained_decoding",
            Self::SessionPrefixCache => "session_prefix_cache",
            Self::LocalResident => "local_resident",
            Self::RemoteApi => "remote_api",
            Self::VisionMultimodal => "vision_multimodal",
        }
    }

    /// Human-readable label for UI badges.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::ToolsViaPrompt => "tools via prompt",
            Self::SeparateReasoning => "reasoning channel",
            Self::ConstrainedDecoding => "constrained JSON",
            Self::SessionPrefixCache => "prefix cache",
            Self::LocalResident => "local model",
            Self::RemoteApi => "remote API",
            Self::VisionMultimodal => "vision multimodal",
        }
    }

    /// User-facing description explaining the badge.
    #[must_use]
    pub const fn description(self) -> &'static str {
        match self {
            Self::ToolsViaPrompt => {
                "Model lacks native tool calling; tool invocations are parsed from prompt syntax"
            }
            Self::SeparateReasoning => "Model outputs reasoning trace into a separate channel",
            Self::ConstrainedDecoding => {
                "Outputs are strictly constrained to requested grammar or schema"
            }
            Self::SessionPrefixCache => "Prefix cache state is reused across multi-turn exchanges",
            Self::LocalResident => "Running on local GPU/NPU device memory",
            Self::RemoteApi => "Inference executed on remote cloud endpoint",
            Self::VisionMultimodal => "Multimodal image inputs are supported",
        }
    }
}

impl fmt::Display for CapabilityBadge {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.label())
    }
}

/// Strongly typed errors in capability negotiation and invariant validation.
#[derive(Debug, thiserror::Error, Clone, PartialEq, Eq)]
pub enum CapabilityError {
    /// Context length exceeded the model maximum limit.
    #[error("context length exceeded: required {required} tokens, but model maximum is {max}")]
    ContextExceeded {
        /// Number of tokens in the request.
        required: usize,
        /// Maximum allowable tokens for this model.
        max: usize,
    },

    /// Request required a modality not supported by the model.
    #[error(
        "unsupported modality: required {required_bits:02x}, but model only supports {supported_bits:02x}"
    )]
    UnsupportedModality {
        /// Bitmask of required modalities.
        required_bits: u8,
        /// Bitmask of supported modalities.
        supported_bits: u8,
    },

    /// Model does not support tool calling.
    #[error("model '{model}' does not support tool calling (style: none)")]
    NoToolCallingSupport {
        /// Model identifier.
        model: String,
    },

    /// Mid-turn backend failover attempt rejected.
    #[error(
        "mid-turn backend failover forbidden: turn started on '{start_backend}' and cannot failover to '{requested_backend}'"
    )]
    MidTurnFailoverForbidden {
        /// Backend where generation started.
        start_backend: String,
        /// Backend requested mid-turn.
        requested_backend: String,
    },

    /// Multiple resident local models conflict.
    #[error(
        "single local residency conflict: model '{active_model}' is currently resident; model '{requested_model}' requires a swap"
    )]
    ResidencyConflict {
        /// Currently loaded local model.
        active_model: String,
        /// Model attempting to run concurrently.
        requested_model: String,
    },

    /// Constrained decoding requested on an unsupported model.
    #[error("model '{model}' does not support constrained grammar decoding")]
    ConstrainedDecodingUnsupported {
        /// Model identifier.
        model: String,
    },
}

/// Negotiates capabilities between requested run requirements and backend capabilities.
///
/// Returns the list of active [`CapabilityBadge`]s on success, or [`CapabilityError`] on refusal.
///
/// # Errors
/// Returns [`CapabilityError`] if context length is exceeded, unsupported modalities are required,
/// or tools are required on a model with `ToolCallingStyle::None`.
pub fn negotiate_capabilities(
    has_tools: bool,
    required_modalities: ModalitySet,
    prompt_tokens: usize,
    caps: &ModelCapabilities,
) -> Result<Vec<CapabilityBadge>, CapabilityError> {
    let max_ctx = caps.max_context.get() as usize;
    if prompt_tokens > max_ctx {
        return Err(CapabilityError::ContextExceeded {
            required: prompt_tokens,
            max: max_ctx,
        });
    }

    if !caps.modalities.contains(required_modalities) {
        return Err(CapabilityError::UnsupportedModality {
            required_bits: required_modalities.bits(),
            supported_bits: caps.modalities.bits(),
        });
    }

    let mut badges = Vec::new();
    if has_tools {
        match caps.tool_calling {
            ToolCallingStyle::None => {
                return Err(CapabilityError::NoToolCallingSupport {
                    model: "target_model".to_owned(),
                });
            }
            ToolCallingStyle::PromptedParser => {
                badges.push(CapabilityBadge::ToolsViaPrompt);
            }
            ToolCallingStyle::Native => {}
        }
    }

    if caps.supports_reasoning() {
        badges.push(CapabilityBadge::SeparateReasoning);
    }
    if caps.supports_constrained_decoding() {
        badges.push(CapabilityBadge::ConstrainedDecoding);
    }
    if caps.supports_session_reuse() {
        badges.push(CapabilityBadge::SessionPrefixCache);
    }
    if caps.modalities.contains_image_in() {
        badges.push(CapabilityBadge::VisionMultimodal);
    }

    Ok(badges)
}

/// Validates that required modalities are supported by the model capabilities.
///
/// # Errors
/// Returns [`CapabilityError::UnsupportedModality`] if required modalities are missing.
pub const fn validate_modality(
    caps: &ModelCapabilities,
    required: ModalitySet,
) -> Result<(), CapabilityError> {
    if caps.modalities.contains(required) {
        Ok(())
    } else {
        Err(CapabilityError::UnsupportedModality {
            required_bits: required.bits(),
            supported_bits: caps.modalities.bits(),
        })
    }
}

/// Validates that total token count fits within context window limits.
///
/// # Errors
/// Returns [`CapabilityError::ContextExceeded`] if `total_tokens` exceeds maximum context.
pub const fn validate_context(
    caps: &ModelCapabilities,
    total_tokens: usize,
) -> Result<(), CapabilityError> {
    let max = caps.max_context.get() as usize;
    if total_tokens <= max {
        Ok(())
    } else {
        Err(CapabilityError::ContextExceeded {
            required: total_tokens,
            max,
        })
    }
}
