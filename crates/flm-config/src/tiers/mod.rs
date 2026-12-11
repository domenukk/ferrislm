#![forbid(unsafe_code)]
//! Unified model tier slots, cloud provider presets, use-case tags, and pre-agent triage types.
//!
//! Defines [`ModelTierSlot`] (`Tiny`, `Small`, `Large`, `SmallCloud`, `LargeCloud`),
//! [`CloudProviderPreset`], [`ModelUseCaseTag`], and [`TriageDecision`].

use std::{collections::BTreeSet, fmt, str::FromStr};

use serde::{Deserialize, Serialize};

mod descriptors;
pub use descriptors::{
    ALL_MODEL_TIER_DESCRIPTORS, ModelTierDescriptor, format_tier_routing_rubric,
};

/// Canonical string identifier for the `Tiny` local model tier.
pub const TIER_TINY_STR: &str = "tiny";
/// Canonical string identifier for the `Small` local model tier.
pub const TIER_SMALL_STR: &str = "small";
/// Canonical string identifier for the `Medium` local model tier.
pub const TIER_MEDIUM_STR: &str = "medium";
/// Canonical string identifier for the `Large` local model tier.
pub const TIER_LARGE_STR: &str = "large";
/// Canonical string identifier for the `XLarge` local model tier.
pub const TIER_XLARGE_STR: &str = "xlarge";
/// Canonical string identifier for the `SmallCloud` remote model tier.
pub const TIER_SMALL_CLOUD_STR: &str = "small_cloud";
/// Canonical string identifier for the `LargeCloud` remote model tier.
pub const TIER_LARGE_CLOUD_STR: &str = "large_cloud";

/// Canonical dot-path configuration key for `[model_tiers].orchestrator_subagent_mode` (`L194.B`).
pub const MODEL_TIERS_ORCHESTRATOR_SUBAGENT_MODE_KEY: &str =
    "model_tiers.orchestrator_subagent_mode";
/// Canonical serialized string for [`OrchestratorSubagentMode::Disabled`].
pub const ORCHESTRATOR_MODE_DISABLED_STR: &str = "disabled";
/// Canonical serialized string for [`OrchestratorSubagentMode::Auto`].
pub const ORCHESTRATOR_MODE_AUTO_STR: &str = "auto";
/// Canonical serialized string for [`OrchestratorSubagentMode::PreferSmallSubagents`].
pub const ORCHESTRATOR_MODE_PREFER_SMALL_SUBAGENTS_STR: &str = "prefer_small_subagents";
/// Canonical serialized string for [`OrchestratorSubagentMode::ForceSharedPrefill`].
pub const ORCHESTRATOR_MODE_FORCE_SHARED_PREFILL_STR: &str = "force_shared_prefill";

/// Prefix- & residency-aware orchestrator scheduling mode for spawned subagent waves (`L193.B`, `L194.B`).
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize, schemars::JsonSchema,
)]
#[serde(rename_all = "snake_case")]
pub enum OrchestratorSubagentMode {
    /// Strictly honor raw requested tier or parent fallback without orchestrator cost routing.
    Disabled,
    /// Cost- & residency-aware: use a co-resident smaller model when `T_small_wave < T_parent_reuse`
    /// and `!coalesce_onto_active`, otherwise reuse the active resident model and its warm prefill.
    #[default]
    Auto,
    /// Prefer a co-resident smaller model whenever available without weight eviction unless
    /// concurrent in-flight turns coalesce onto the active model's prefill.
    #[serde(alias = "prefer-small-subagents", alias = "prefer_small")]
    PreferSmallSubagents,
    /// Always keep subagents on the parent/active model to maximize shared KV prefill reuse.
    #[serde(alias = "force-shared-prefill", alias = "shared_prefill")]
    ForceSharedPrefill,
}

impl OrchestratorSubagentMode {
    /// Ordered array of all 4 canonical orchestrator subagent modes.
    pub const ALL: [Self; 4] = [
        Self::Disabled,
        Self::Auto,
        Self::PreferSmallSubagents,
        Self::ForceSharedPrefill,
    ];

    /// Returns the canonical `snake_case` wire representation.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Disabled => ORCHESTRATOR_MODE_DISABLED_STR,
            Self::Auto => ORCHESTRATOR_MODE_AUTO_STR,
            Self::PreferSmallSubagents => ORCHESTRATOR_MODE_PREFER_SMALL_SUBAGENTS_STR,
            Self::ForceSharedPrefill => ORCHESTRATOR_MODE_FORCE_SHARED_PREFILL_STR,
        }
    }
}

impl fmt::Display for OrchestratorSubagentMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for OrchestratorSubagentMode {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let normalized = s.trim().to_ascii_lowercase().replace('-', "_");
        match normalized.as_str() {
            ORCHESTRATOR_MODE_DISABLED_STR => Ok(Self::Disabled),
            ORCHESTRATOR_MODE_AUTO_STR => Ok(Self::Auto),
            ORCHESTRATOR_MODE_PREFER_SMALL_SUBAGENTS_STR | "prefer_small" => {
                Ok(Self::PreferSmallSubagents)
            }
            ORCHESTRATOR_MODE_FORCE_SHARED_PREFILL_STR | "shared_prefill" => {
                Ok(Self::ForceSharedPrefill)
            }
            other => Err(format!(
                "unknown orchestrator subagent mode '{other}' (expected one of: {ORCHESTRATOR_MODE_DISABLED_STR}, {ORCHESTRATOR_MODE_AUTO_STR}, {ORCHESTRATOR_MODE_PREFER_SMALL_SUBAGENTS_STR}, {ORCHESTRATOR_MODE_FORCE_SHARED_PREFILL_STR})"
            )),
        }
    }
}

/// Thinking budget in tokens for [`RecommendedThinkingMode::Off`].
pub const THINKING_BUDGET_OFF_TOKENS: u32 = 0;
/// Thinking budget in tokens for [`RecommendedThinkingMode::Light`].
pub const THINKING_BUDGET_LIGHT_TOKENS: u32 = 1024;
/// Thinking budget in tokens for [`RecommendedThinkingMode::Normal`].
pub const THINKING_BUDGET_NORMAL_TOKENS: u32 = 2048;
/// Thinking budget in tokens for [`RecommendedThinkingMode::Deep`].
pub const THINKING_BUDGET_DEEP_TOKENS: u32 = 8192;
/// Thinking budget in tokens for [`RecommendedThinkingMode::Max`].
pub const THINKING_BUDGET_MAX_TOKENS: u32 = 16384;

/// Active model size / locality tier category.
///
/// Multiple models in the catalogue may carry a [`ModelTierSlot`] as a candidate filter tag,
/// but **at most ONE model can be assigned as the active model per [`ModelTierSlot`]** in [`ActiveTierRoster`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ModelTierSlot {
    /// Sub-2B ultra-fast on-device pre-agent router and trivial responder (`0.5B–2B`, e.g. `qwen3.5-0.8b`, `qwen3.5-2b`, `gemma-4-e2b`).
    #[serde(alias = "nano", alias = "local_tiny")]
    Tiny,
    /// Compact on-device model (`2B–4B`, e.g. `qwen3.5-4b`, `gemma-4-e4b`, `smollm3-3b`).
    #[serde(alias = "compact", alias = "standard", alias = "local_small")]
    Small,
    /// Balanced workhorse on-device model (`6B–9B`, e.g. `edge0-8b`, `qwen3.8-flash-next`, `qwen3.5-9b`).
    #[serde(alias = "local_medium")]
    Medium,
    /// High-capacity on-device model (`12B–20B`, e.g. `gemma-4-12b`, `mimo-v2.6-flash`, `llama-4-scout`).
    #[serde(alias = "local_large")]
    Large,
    /// Flagship on-device model (`26B–70B+`, e.g. `edge0-35b`, `gemma-4-26b-a4b`).
    #[serde(rename = "xlarge", alias = "local_xlarge", alias = "x_large")]
    XLarge,
    /// Fast, cost-efficient cloud model explicitly configured by the user.
    #[serde(alias = "cloud_small", alias = "small-cloud")]
    SmallCloud,
    /// Frontier reasoning cloud model explicitly configured by the user.
    #[serde(alias = "cloud_large", alias = "large-cloud", alias = "flagship")]
    LargeCloud,
}

impl ModelTierSlot {
    /// Ordered array of all 7 canonical model tier slots from smallest local to largest cloud.
    pub const ALL: [Self; 7] = [
        Self::Tiny,
        Self::Small,
        Self::Medium,
        Self::Large,
        Self::XLarge,
        Self::SmallCloud,
        Self::LargeCloud,
    ];

    /// Ordered array of local on-device model tier slots.
    pub const LOCAL_TIERS: [Self; 5] = [
        Self::Tiny,
        Self::Small,
        Self::Medium,
        Self::Large,
        Self::XLarge,
    ];

    /// Ordered array of remote cloud model tier slots.
    pub const CLOUD_TIERS: [Self; 2] = [Self::SmallCloud, Self::LargeCloud];

    /// Canonical `snake_case` identifier string.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Tiny => TIER_TINY_STR,
            Self::Small => TIER_SMALL_STR,
            Self::Medium => TIER_MEDIUM_STR,
            Self::Large => TIER_LARGE_STR,
            Self::XLarge => TIER_XLARGE_STR,
            Self::SmallCloud => TIER_SMALL_CLOUD_STR,
            Self::LargeCloud => TIER_LARGE_CLOUD_STR,
        }
    }

    /// Human-readable display label for UI chips and CLI tables.
    #[must_use]
    pub const fn display_name(self) -> &'static str {
        match self {
            Self::Tiny => "Tiny (Local)",
            Self::Small => "Small (Local)",
            Self::Medium => "Medium (Local)",
            Self::Large => "Large (Local)",
            Self::XLarge => "XLarge (Local)",
            Self::SmallCloud => "Small Cloud",
            Self::LargeCloud => "Large Cloud",
        }
    }

    /// Canonical capability and user-facing selection descriptor shared across triage, CLI, and UI.
    #[must_use]
    pub const fn descriptor(self) -> &'static ModelTierDescriptor {
        match self {
            Self::Tiny => &ALL_MODEL_TIER_DESCRIPTORS[0],
            Self::Small => &ALL_MODEL_TIER_DESCRIPTORS[1],
            Self::Medium => &ALL_MODEL_TIER_DESCRIPTORS[2],
            Self::Large => &ALL_MODEL_TIER_DESCRIPTORS[3],
            Self::XLarge => &ALL_MODEL_TIER_DESCRIPTORS[4],
            Self::SmallCloud => &ALL_MODEL_TIER_DESCRIPTORS[5],
            Self::LargeCloud => &ALL_MODEL_TIER_DESCRIPTORS[6],
        }
    }

    /// Plain-English summary of the tasks this tier is best suited for.
    #[must_use]
    pub const fn best_for(self) -> &'static str {
        self.descriptor().best_for
    }

    /// Returns `true` if this tier executes locally on the device.
    #[must_use]
    pub const fn is_local(self) -> bool {
        matches!(
            self,
            Self::Tiny | Self::Small | Self::Medium | Self::Large | Self::XLarge
        )
    }

    /// Returns `true` if this tier executes over a remote/cloud API endpoint.
    #[must_use]
    pub const fn is_cloud(self) -> bool {
        matches!(self, Self::SmallCloud | Self::LargeCloud)
    }

    /// Monotonic capability/size rank (`0` = `Tiny`, `6` = `LargeCloud`).
    #[must_use]
    pub const fn rank(self) -> u8 {
        match self {
            Self::Tiny => 0,
            Self::Small => 1,
            Self::Medium => 2,
            Self::Large => 3,
            Self::XLarge => 4,
            Self::SmallCloud => 5,
            Self::LargeCloud => 6,
        }
    }

    /// Returns candidate higher tiers strictly above `self`, filtered by `cloud_policy` and `is_offline`.
    #[must_use]
    pub fn permitted_higher_tiers(
        self,
        cloud_policy: TurnCloudPolicy,
        is_offline: bool,
    ) -> Vec<Self> {
        let mut out = Vec::with_capacity(6);
        for candidate in Self::ALL {
            if candidate.rank() <= self.rank() {
                continue;
            }
            if candidate.is_cloud() && (is_offline || !cloud_policy.allows_cloud()) {
                continue;
            }
            if candidate.is_local() && cloud_policy == TurnCloudPolicy::ForceCloudWithPreAgent {
                continue;
            }
            out.push(candidate);
        }
        out
    }

    /// Ordered initial tier fallback sequence when no agent is currently in flight (`in_flight == 0`).
    #[must_use]
    pub fn initial_fallback_sequence(cloud_policy: TurnCloudPolicy, is_offline: bool) -> Vec<Self> {
        match cloud_policy {
            TurnCloudPolicy::Auto => {
                if is_offline {
                    vec![
                        Self::Tiny,
                        Self::Small,
                        Self::Medium,
                        Self::Large,
                        Self::XLarge,
                    ]
                } else {
                    vec![
                        Self::Tiny,
                        Self::Small,
                        Self::Medium,
                        Self::Large,
                        Self::XLarge,
                        Self::SmallCloud,
                        Self::LargeCloud,
                    ]
                }
            }
            TurnCloudPolicy::DisableCloud => vec![
                Self::Tiny,
                Self::Small,
                Self::Medium,
                Self::Large,
                Self::XLarge,
            ],
            TurnCloudPolicy::ForceCloudWithPreAgent => {
                if is_offline {
                    vec![
                        Self::Tiny,
                        Self::Small,
                        Self::Medium,
                        Self::Large,
                        Self::XLarge,
                    ]
                } else {
                    vec![Self::Tiny, Self::SmallCloud, Self::LargeCloud]
                }
            }
            TurnCloudPolicy::ForceCloudDirect => {
                if is_offline {
                    Vec::new()
                } else {
                    vec![Self::SmallCloud, Self::LargeCloud]
                }
            }
        }
    }
}

impl fmt::Display for ModelTierSlot {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for ModelTierSlot {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().replace('-', "_").as_str() {
            "tiny" | "nano" | "local_tiny" => Ok(Self::Tiny),
            "small" | "compact" | "standard" | "local_small" => Ok(Self::Small),
            "medium" | "local_medium" => Ok(Self::Medium),
            "large" | "local_large" => Ok(Self::Large),
            "xlarge" | "x_large" | "local_xlarge" => Ok(Self::XLarge),
            "small_cloud" | "cloud_small" | "fast_cloud" => Ok(Self::SmallCloud),
            "large_cloud" | "cloud_large" | "flagship" | "frontier_cloud" => Ok(Self::LargeCloud),
            other => Err(format!(
                "unknown model tier '{other}' (expected one of: tiny, small, medium, large, xlarge, small_cloud, large_cloud)"
            )),
        }
    }
}

/// Special-purpose functional tags assignable to local or remote models for filtering and dedicated pipeline routing.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ModelUseCaseTag {
    /// General conversational assistant and reasoning.
    GeneralChat,
    /// Software engineering, code generation, and refactoring.
    Coding,
    /// Structured agentic tool calling and MCP execution.
    ToolUse,
    /// Multimodal image/document/video visual understanding and OCR.
    VisionUnderstanding,
    /// Speech-to-Text (STT) and audio recognition (e.g. Whisper, Conformer, Gemini Audio).
    VoiceRecognition,
    /// Text-to-Speech (TTS) and neural voice synthesis (e.g. `Qwen3-TTS`, `PocketTTS`, Cloud TTS).
    SpeechSynthesis,
    /// Image generation and editing (e.g. Imagen, DALL-E, Flux endpoints).
    ImageGeneration,
    /// Text/multimodal semantic embeddings and RAG retrieval.
    Embedding,
}

impl ModelUseCaseTag {
    /// All canonical special use-case tags.
    pub const ALL: [Self; 8] = [
        Self::GeneralChat,
        Self::Coding,
        Self::ToolUse,
        Self::VisionUnderstanding,
        Self::VoiceRecognition,
        Self::SpeechSynthesis,
        Self::ImageGeneration,
        Self::Embedding,
    ];

    /// Canonical `snake_case` identifier string.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::GeneralChat => "general_chat",
            Self::Coding => "coding",
            Self::ToolUse => "tool_use",
            Self::VisionUnderstanding => "vision_understanding",
            Self::VoiceRecognition => "voice_recognition",
            Self::SpeechSynthesis => "speech_synthesis",
            Self::ImageGeneration => "image_generation",
            Self::Embedding => "embedding",
        }
    }

    /// Human-readable label for UI chips and filter menus.
    #[must_use]
    pub const fn display_name(self) -> &'static str {
        match self {
            Self::GeneralChat => "General Chat",
            Self::Coding => "Coding",
            Self::ToolUse => "Tool Use",
            Self::VisionUnderstanding => "Vision & OCR",
            Self::VoiceRecognition => "Voice Recognition",
            Self::SpeechSynthesis => "Speech Synthesis",
            Self::ImageGeneration => "Image Generation",
            Self::Embedding => "Embeddings",
        }
    }

    /// Automatically derives baseline use-case tags from modality and tool capabilities.
    #[must_use]
    pub fn derive_default_tags(
        model_id: &str,
        supports_vision: bool,
        supports_audio: bool,
        supports_tools: bool,
    ) -> BTreeSet<Self> {
        let mut tags = BTreeSet::new();
        let lower = model_id.to_ascii_lowercase();
        if ["imagen", "dall-e", "flux", "stable-diffusion"]
            .iter()
            .any(|k| lower.contains(k))
        {
            tags.insert(Self::ImageGeneration);
            return tags;
        }
        if ["whisper", "conformer", "stt"]
            .iter()
            .any(|k| lower.contains(k))
        {
            tags.insert(Self::VoiceRecognition);
            return tags;
        }
        if ["tts", "speech", "kokoro"]
            .iter()
            .any(|k| lower.contains(k))
        {
            tags.insert(Self::SpeechSynthesis);
            return tags;
        }
        if ["embed", "bge-", "nomic-embed"]
            .iter()
            .any(|k| lower.contains(k))
        {
            tags.insert(Self::Embedding);
            return tags;
        }
        tags.insert(Self::GeneralChat);
        if [
            "code",
            "codestral",
            "qwen",
            "claude",
            "gemini",
            "gpt-4",
            "deepseek",
            "bailing",
        ]
        .iter()
        .any(|k| lower.contains(k))
        {
            tags.insert(Self::Coding);
        }
        if supports_tools {
            tags.insert(Self::ToolUse);
        }
        if supports_vision {
            tags.insert(Self::VisionUnderstanding);
        }
        if supports_audio {
            tags.insert(Self::VoiceRecognition);
        }
        tags
    }
}

impl fmt::Display for ModelUseCaseTag {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for ModelUseCaseTag {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().replace('-', "_").as_str() {
            "general_chat" | "chat" | "general" => Ok(Self::GeneralChat),
            "coding" | "code" => Ok(Self::Coding),
            "tool_use" | "tools" | "agent" => Ok(Self::ToolUse),
            "vision_understanding" | "vision" | "image" => Ok(Self::VisionUnderstanding),
            "voice_recognition" | "stt" | "audio" | "voice" => Ok(Self::VoiceRecognition),
            "speech_synthesis" | "tts" | "speech" => Ok(Self::SpeechSynthesis),
            "image_generation" | "image_gen" | "imagen" => Ok(Self::ImageGeneration),
            "embedding" | "embeddings" => Ok(Self::Embedding),
            other => Err(format!("unknown model use-case tag '{other}'")),
        }
    }
}

/// Pre-filled Cloud & Remote API provider templates for adding remote models into the unified model catalogue.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default, Serialize, Deserialize,
)]
#[serde(rename_all = "snake_case")]
pub enum CloudProviderPreset {
    /// Google Gemini API (`https://generativelanguage.googleapis.com/v1beta`).
    #[default]
    #[serde(alias = "gemini")]
    Google,
    /// Anthropic Claude API (`https://api.anthropic.com/v1/messages`).
    Anthropic,
    /// `OpenAI` API (`https://api.openai.com/v1/chat/completions`).
    #[serde(alias = "openai")]
    OpenAi,
    /// Mistral AI API (`https://api.mistral.ai/v1/chat/completions`).
    Mistral,
    /// `OpenRouter` unified API (`https://openrouter.ai/api/v1/chat/completions`).
    #[serde(alias = "openrouter")]
    OpenRouter,
    /// Groq Cloud API (`https://api.groq.com/openai/v1/chat/completions`).
    Groq,
    /// `DeepSeek` API (`https://api.deepseek.com/v1/chat/completions`).
    #[serde(alias = "deepseek")]
    DeepSeek,
    /// Self-hosted `flm-serve` or peer ferrisLM instance.
    #[serde(alias = "flm-serve")]
    FlmServe,
    /// Custom `OpenAI`-compatible HTTP/SSE endpoint.
    Custom,
}

impl CloudProviderPreset {
    /// All pre-filled provider presets surfaced in the Add Cloud Model wizard.
    pub const ALL: [Self; 9] = [
        Self::Google,
        Self::Anthropic,
        Self::OpenAi,
        Self::Mistral,
        Self::OpenRouter,
        Self::Groq,
        Self::DeepSeek,
        Self::FlmServe,
        Self::Custom,
    ];

    /// Canonical `snake_case` identifier.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Google => "google",
            Self::Anthropic => "anthropic",
            Self::OpenAi => "openai",
            Self::Mistral => "mistral",
            Self::OpenRouter => "openrouter",
            Self::Groq => "groq",
            Self::DeepSeek => "deepseek",
            Self::FlmServe => "flm_serve",
            Self::Custom => "custom",
        }
    }

    /// Human-readable provider label.
    #[must_use]
    pub const fn display_name(self) -> &'static str {
        match self {
            Self::Google => "Google Gemini",
            Self::Anthropic => "Anthropic Claude",
            Self::OpenAi => "OpenAI",
            Self::Mistral => "Mistral AI",
            Self::OpenRouter => "OpenRouter",
            Self::Groq => "Groq",
            Self::DeepSeek => "DeepSeek",
            Self::FlmServe => "flm-serve / Local Peer",
            Self::Custom => "Custom Endpoint",
        }
    }

    /// Pre-filled default base/chat endpoint URL for this provider.
    #[must_use]
    pub const fn default_endpoint(self) -> &'static str {
        match self {
            Self::Google => "https://generativelanguage.googleapis.com/v1beta",
            Self::Anthropic => "https://api.anthropic.com/v1/messages",
            Self::OpenAi => "https://api.openai.com/v1/chat/completions",
            Self::Mistral => "https://api.mistral.ai/v1/chat/completions",
            Self::OpenRouter => "https://openrouter.ai/api/v1/chat/completions",
            Self::Groq => "https://api.groq.com/openai/v1/chat/completions",
            Self::DeepSeek => "https://api.deepseek.com/v1/chat/completions",
            Self::FlmServe => "http://127.0.0.1:8080/v1/chat/completions",
            Self::Custom => "",
        }
    }

    /// Standard environment variable names holding this provider's API key.
    #[must_use]
    pub const fn default_api_key_env_vars(self) -> &'static [&'static str] {
        match self {
            Self::Google => &["GEMINI_API_KEY", "GOOGLE_API_KEY"],
            Self::Anthropic => &["ANTHROPIC_API_KEY"],
            Self::OpenAi => &["OPENAI_API_KEY"],
            Self::Mistral => &["MISTRAL_API_KEY"],
            Self::OpenRouter => &["OPENROUTER_API_KEY"],
            Self::Groq => &["GROQ_API_KEY"],
            Self::DeepSeek => &["DEEPSEEK_API_KEY"],
            Self::FlmServe => &["FLM_API_KEY"],
            Self::Custom => &[],
        }
    }

    /// Resolves the HTTP GET URL used to auto-discover model context window and multimodal capabilities.
    #[must_use]
    pub fn models_discovery_url(self, endpoint_url: &str, remote_model_id: &str) -> String {
        let base = if endpoint_url.trim().is_empty() {
            self.default_endpoint()
        } else {
            endpoint_url.trim().trim_end_matches('/')
        };
        match self {
            Self::Google => {
                let clean_model = remote_model_id.trim().trim_start_matches("models/");
                let v1beta_root = base
                    .split("/models")
                    .next()
                    .unwrap_or(base)
                    .trim_end_matches('/');
                if clean_model.is_empty() {
                    format!("{v1beta_root}/models")
                } else {
                    format!("{v1beta_root}/models/{clean_model}")
                }
            }
            Self::Anthropic => {
                let root = base
                    .trim_end_matches("/messages")
                    .trim_end_matches("/v1")
                    .trim_end_matches('/');
                format!("{root}/v1/models")
            }
            _ => {
                let root = base
                    .trim_end_matches("/chat/completions")
                    .trim_end_matches("/v1")
                    .trim_end_matches('/');
                format!("{root}/v1/models")
            }
        }
    }

    /// Derives the fallback display name from the endpoint host and model ID when the user omits a custom name.
    #[must_use]
    pub fn fallback_display_name(endpoint_url: &str, remote_model_id: &str) -> String {
        let trimmed_url = endpoint_url.trim();
        let after_scheme = trimmed_url
            .strip_prefix("https://")
            .or_else(|| trimmed_url.strip_prefix("http://"))
            .unwrap_or(trimmed_url)
            .trim_end_matches('/');
        let host = after_scheme
            .split('/')
            .next()
            .filter(|h| !h.is_empty())
            .unwrap_or("remote");
        let clean_model = remote_model_id.trim();
        if clean_model.is_empty() {
            after_scheme.to_owned()
        } else {
            format!("{host}/{clean_model}")
        }
    }
}

/// Thinking intensity level recommended by the pre-agent router or pinned by the user.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default, Serialize, Deserialize,
)]
#[serde(rename_all = "snake_case")]
pub enum RecommendedThinkingMode {
    /// Disable `<think>` reasoning (`0` tokens) for fast, direct responses.
    #[serde(alias = "none", alias = "fast", alias = "fast_no_think")]
    Off,
    /// Brief `<think>` pass (`1,024` token budget) for straightforward multi-step or tool queries.
    #[serde(alias = "low", alias = "brief")]
    Light,
    /// Standard balanced `<think>` pass (`2,048` token budget).
    #[default]
    #[serde(alias = "auto", alias = "standard", alias = "medium")]
    Normal,
    /// Extended `<think>` pass (`8,192` token budget) for complex coding, math, and architecture tasks.
    #[serde(alias = "high", alias = "deep_think", alias = "intense")]
    Deep,
    /// Maximum `<think>` pass (`16,384` token budget) for frontier research and hard proofs.
    #[serde(alias = "maximum", alias = "ultra")]
    Max,
}

impl RecommendedThinkingMode {
    /// Returns the concrete thinking token budget corresponding to this intensity mode.
    #[must_use]
    pub const fn token_budget(self) -> u32 {
        match self {
            Self::Off => THINKING_BUDGET_OFF_TOKENS,
            Self::Light => THINKING_BUDGET_LIGHT_TOKENS,
            Self::Normal => THINKING_BUDGET_NORMAL_TOKENS,
            Self::Deep => THINKING_BUDGET_DEEP_TOKENS,
            Self::Max => THINKING_BUDGET_MAX_TOKENS,
        }
    }

    /// Canonical `snake_case` string representation.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Light => "light",
            Self::Normal => "normal",
            Self::Deep => "deep",
            Self::Max => "max",
        }
    }

    /// Returns `true` if thinking tokens are enabled (`token_budget() > 0`).
    #[must_use]
    pub const fn is_enabled(self) -> bool {
        self.token_budget() > 0
    }
}

impl fmt::Display for RecommendedThinkingMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Estimated task complexity evaluated by the pre-agent router.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default, Serialize, Deserialize,
)]
#[serde(rename_all = "snake_case")]
pub enum TaskComplexity {
    /// Greeting, simple factual recall, formatting, or short arithmetic answerable directly by `Tiny`.
    #[default]
    Trivial,
    /// Simple single-tool or short local task manageable by `Tiny` or `Small`.
    Low,
    /// Multi-step reasoning or code modification suited for `Small` or `SmallCloud`.
    Moderate,
    /// Complex multi-file refactoring, deep analysis, or long-context synthesis suited for `Large` or `LargeCloud`.
    High,
    /// Frontier algorithmic, architectural, or deep research problem requiring `Large` / `LargeCloud` with `Deep`/`Max` thinking.
    Frontier,
}

impl TaskComplexity {
    /// Canonical lowercase label.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Trivial => "trivial",
            Self::Low => "low",
            Self::Moderate => "moderate",
            Self::High => "high",
            Self::Frontier => "frontier",
        }
    }
}

/// Per-request or session cloud routing policy.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default, Serialize, Deserialize,
)]
#[serde(rename_all = "snake_case")]
pub enum TurnCloudPolicy {
    /// Allow routing across both local tiers (`Tiny`, `Small`, `Large`) and cloud tiers (`SmallCloud`, `LargeCloud`).
    #[default]
    Auto,
    /// Strictly disable cloud models for this turn (`Tiny -> Small -> Large` only).
    #[serde(alias = "local_only", alias = "no_cloud")]
    DisableCloud,
    /// Force cloud for complex tasks while STILL running the `Tiny` local pre-agent first:
    /// `Tiny` handles trivial `(a) DirectReply` / `(b) ContinueWithTools` locally for free,
    /// and if escalation `(c)` is needed, larger local models (`Small`, `Large`) are ignored in favor of `SmallCloud`/`LargeCloud`!
    #[serde(alias = "force_cloud_pre_agent", alias = "cloud_with_tiny")]
    ForceCloudWithPreAgent,
    /// Bypass all local models and route directly to `SmallCloud` / `LargeCloud`.
    ForceCloudDirect,
}

impl TurnCloudPolicy {
    /// Returns `true` if cloud tiers (`SmallCloud`, `LargeCloud`) are allowed by this policy.
    #[must_use]
    pub const fn allows_cloud(self) -> bool {
        !matches!(self, Self::DisableCloud)
    }

    /// Canonical `snake_case` identifier.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::DisableCloud => "disable_cloud",
            Self::ForceCloudWithPreAgent => "force_cloud_with_pre_agent",
            Self::ForceCloudDirect => "force_cloud_direct",
        }
    }

    /// Short selector suffix used in `auto:<policy>` model selectors (see [`ModelSelector`]).
    #[must_use]
    pub const fn selector_suffix(self) -> &'static str {
        match self {
            Self::Auto => "",
            Self::DisableCloud => SELECTOR_POLICY_LOCAL,
            Self::ForceCloudWithPreAgent => SELECTOR_POLICY_CLOUD,
            Self::ForceCloudDirect => SELECTOR_POLICY_CLOUD_DIRECT,
        }
    }
}

impl fmt::Display for TurnCloudPolicy {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for TurnCloudPolicy {
    type Err = String;

    /// Single source of truth for cloud-policy spellings accepted by the app, CLI and HTTP API.
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().replace('-', "_").as_str() {
            "" | "auto" => Ok(Self::Auto),
            "disable_cloud" | "local" | "local_only" | "no_cloud" => Ok(Self::DisableCloud),
            "force_cloud_with_pre_agent"
            | "force_cloud_pre_agent"
            | "force_cloud"
            | "cloud"
            | "cloud_with_tiny" => Ok(Self::ForceCloudWithPreAgent),
            "force_cloud_direct" | "cloud_direct" => Ok(Self::ForceCloudDirect),
            other => Err(format!(
                "unknown cloud policy '{other}' (expected one of: auto, local, cloud, cloud_direct)"
            )),
        }
    }
}

/// Selector keyword requesting smart routing (`auto`, `auto:<policy>`).
pub const SELECTOR_AUTO: &str = "auto";
/// Prefix separating `auto` from its cloud policy (`auto:local`).
pub const SELECTOR_AUTO_PREFIX: &str = "auto:";
/// Prefix pinning a tier slot (`tier:large`).
pub const SELECTOR_TIER_PREFIX: &str = "tier:";
/// `auto:` suffix for [`TurnCloudPolicy::DisableCloud`].
pub const SELECTOR_POLICY_LOCAL: &str = "local";
/// `auto:` suffix for [`TurnCloudPolicy::ForceCloudWithPreAgent`].
pub const SELECTOR_POLICY_CLOUD: &str = "cloud";
/// `auto:` suffix for [`TurnCloudPolicy::ForceCloudDirect`].
pub const SELECTOR_POLICY_CLOUD_DIRECT: &str = "cloud_direct";

/// What a caller asked for in a `model` field: smart routing, a tier, or a concrete model.
///
/// Grammar (case-insensitive keywords, model IDs kept verbatim):
/// - `auto` · `auto:local` · `auto:cloud` · `auto:cloud_direct` → [`ModelSelector::Auto`]
/// - `tier:<slot>` (e.g. `tier:large`; `tier:auto` is an alias of `auto`) → [`ModelSelector::Tier`]
/// - anything else → [`ModelSelector::Model`]
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum ModelSelector {
    /// Let the smart tier scheduler pick the model under this cloud policy.
    Auto(TurnCloudPolicy),
    /// Use whichever model is assigned to this tier slot.
    Tier(ModelTierSlot),
    /// Use exactly this model ID.
    Model(String),
}

impl ModelSelector {
    /// Parses a `model` selector string.
    ///
    /// # Errors
    /// Returns an error for an empty selector, an unknown `auto:` policy, or an unknown `tier:` slot.
    pub fn parse(raw: &str) -> Result<Self, String> {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return Err("model selector must not be empty".to_owned());
        }
        let lower = trimmed.to_ascii_lowercase();
        if lower == SELECTOR_AUTO {
            return Ok(Self::Auto(TurnCloudPolicy::Auto));
        }
        if let Some(policy) = lower.strip_prefix(SELECTOR_AUTO_PREFIX) {
            return policy.parse().map(Self::Auto);
        }
        if let Some(slot) = lower.strip_prefix(SELECTOR_TIER_PREFIX) {
            if slot.trim() == SELECTOR_AUTO {
                return Ok(Self::Auto(TurnCloudPolicy::Auto));
            }
            return slot.parse().map(Self::Tier);
        }
        Ok(Self::Model(trimmed.to_owned()))
    }

    /// Returns `true` when the scheduler (not the caller) chooses the model.
    #[must_use]
    pub const fn is_routed(&self) -> bool {
        matches!(self, Self::Auto(_) | Self::Tier(_))
    }

    /// Converts this selector into the scheduler's [`TurnRoutingDirective`].
    #[must_use]
    pub fn to_directive(&self) -> TurnRoutingDirective {
        match self {
            Self::Auto(cloud_policy) => TurnRoutingDirective::SmartSchedule {
                cloud_policy: *cloud_policy,
            },
            Self::Tier(tier) => TurnRoutingDirective::PinTier {
                tier: *tier,
                thinking_override: None,
            },
            Self::Model(model_id) => TurnRoutingDirective::PinModel {
                model_id: model_id.clone(),
                thinking_override: None,
            },
        }
    }
}

impl FromStr for ModelSelector {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::parse(s)
    }
}

impl fmt::Display for ModelSelector {
    /// Canonical spelling that [`ModelSelector::parse`] round-trips.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Auto(TurnCloudPolicy::Auto) => f.write_str(SELECTOR_AUTO),
            Self::Auto(policy) => {
                write!(f, "{SELECTOR_AUTO_PREFIX}{}", policy.selector_suffix())
            }
            Self::Tier(tier) => write!(f, "{SELECTOR_TIER_PREFIX}{tier}"),
            Self::Model(id) => f.write_str(id),
        }
    }
}

/// Per-turn routing directive chosen by the user or defaulted from settings.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", tag = "mode")]
pub enum TurnRoutingDirective {
    /// Use the smart tiered scheduler with the specified [`TurnCloudPolicy`].
    SmartSchedule {
        /// Cloud routing constraint for this turn.
        #[serde(default)]
        cloud_policy: TurnCloudPolicy,
    },
    /// Manually pin a specific model ID for this single request (bypasses pre-agent triage).
    PinModel {
        /// Catalogue model identifier to execute.
        model_id: String,
        /// Optional thinking intensity override.
        #[serde(default)]
        thinking_override: Option<RecommendedThinkingMode>,
    },
    /// Manually pin a specific [`ModelTierSlot`] for this single request (bypasses pre-agent triage).
    PinTier {
        /// Target tier slot to execute.
        tier: ModelTierSlot,
        /// Optional thinking intensity override.
        #[serde(default)]
        thinking_override: Option<RecommendedThinkingMode>,
    },
}

impl Default for TurnRoutingDirective {
    fn default() -> Self {
        Self::SmartSchedule {
            cloud_policy: TurnCloudPolicy::Auto,
        }
    }
}

pub mod triage;
pub use triage::*;

#[cfg(test)]
mod tests;
