#![forbid(unsafe_code)]
//! First-Class On-Device OS System AI Models & Unified Model Runtime Family (`crates/flm-config/src/os_models.rs`).
//!
//! Unifies the three fundamental ways an AI model can execute in `ferrisLM`:
//! 1. [`ModelRuntimeFamily::OsSystem`]: Out-of-process OS NPU/ANE system models (`Apple FoundationModels`
//!    on iOS/iPadOS/macOS 26+, `Google AICore / Gemini Nano` on Android 14+, `window.ai` on Web) with
//!    `0 B` app process RAM overhead and `0 B` app storage footprint.
//! 2. [`ModelRuntimeFamily::LocalWeights`]: Self-hosted local weight checkpoints (`flm-engine` `.safetensors`
//!    on WGPU/Vulkan/Metal/CPU; `.gguf` checkpoints are listed with "import required" until converted).
//! 3. [`ModelRuntimeFamily::CloudApi`]: Remote HTTP/SSE cloud API endpoints (`Google`, `Anthropic`, `OpenAI`,
//!    `Mistral`, `OpenRouter`, `FlmServe`).

use std::{collections::BTreeSet, fmt, str::FromStr};

use serde::{Deserialize, Serialize};

use crate::tiers::{ModelTierSlot, ModelUseCaseTag};

/// Canonical catalogue ID for Apple `FoundationModels.framework` (`SystemLanguageModel.default`) on iOS/iPadOS.
pub const OS_MODEL_ID_APPLE_IOS: &str = "os/apple-foundation-models";
/// Canonical catalogue ID for Apple `FoundationModels.framework` (`SystemLanguageModel.default`) on macOS.
pub const OS_MODEL_ID_APPLE_MACOS: &str = "os/apple-foundation-models-macos";
/// Canonical catalogue ID for Google `AICore` (`Gemini Nano`) on Android.
pub const OS_MODEL_ID_ANDROID_GEMINI_NANO: &str = "os/android-gemini-nano";
/// Canonical catalogue ID for the Browser Built-In Prompt API (`window.ai.languageModel`) on Web/WASM.
pub const OS_MODEL_ID_WEB_PROMPT_API: &str = "os/web-prompt-api";

/// Default context window (`4,096` tokens) for OS NPU/ANE system models.
pub const DEFAULT_OS_SYSTEM_MODEL_CONTEXT_TOKENS: u32 = 4_096;

/// Human-readable size tag for zero-storage OS built-in NPU/ANE models.
pub const OS_SYSTEM_MODEL_SIZE_TAG: &str = "OS Built-In · 0 GB App Storage (ANE/NPU)";

/// Canonical status string indicating a GGUF model file requires explicit conversion/import
/// via `flm export` before it can execute as runnable local weights (`L140.D.1`, `L144.A.1`).
pub const GGUF_IMPORT_REQUIRED_STATUS: &str = "import required";

/// Status or readiness of an installed local model checkpoint (`L140.D.1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LocalModelStatus {
    /// Fully runnable native local weights (`.safetensors`).
    Ready,
    /// Model weights in `.gguf` format requiring import before running.
    ImportRequired,
}

impl LocalModelStatus {
    /// Canonical human-readable status tag.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Ready => "ready",
            Self::ImportRequired => GGUF_IMPORT_REQUIRED_STATUS,
        }
    }

    /// Whether this local model is ready to execute directly without import.
    #[must_use]
    pub const fn is_runnable(self) -> bool {
        matches!(self, Self::Ready)
    }
}

impl fmt::Display for LocalModelStatus {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Classifies the readiness status of a local model directory from presence of weight formats (`L140.D.1`).
#[must_use]
pub const fn classify_weights_status(
    has_safetensors: bool,
    has_gguf: bool,
) -> Option<LocalModelStatus> {
    if has_safetensors {
        Some(LocalModelStatus::Ready)
    } else if has_gguf {
        Some(LocalModelStatus::ImportRequired)
    } else {
        None
    }
}

const fn default_true() -> bool {
    true
}

/// Canonical 3-way runtime classification unifying On-Device OS models, Local Weight checkpoints,
/// and Cloud API endpoints across the model catalogue, scheduler, and UI.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ModelRuntimeFamily {
    /// Out-of-process OS NPU/ANE system model (`0 B` app RAM, `0 B` app storage).
    /// Examples: `os/apple-foundation-models`, `os/android-gemini-nano`, `os/web-prompt-api`.
    OsSystem,
    /// Self-hosted local weight checkpoint (`flm-engine` GPU/CPU `.safetensors`).
    /// Checkpoints in `.gguf` format require import before execution (`L140.D.1`, `L144.A.1`).
    LocalWeights,
    /// Remote HTTP/SSE cloud API (`Google`, `Anthropic`, `OpenAI`, `Mistral`, `OpenRouter`, `FlmServe`).
    CloudApi,
}

impl ModelRuntimeFamily {
    /// Ordered array of all 3 runtime families.
    pub const ALL: [Self; 3] = [Self::OsSystem, Self::LocalWeights, Self::CloudApi];

    /// Canonical `snake_case` discriminator string (`"os_system"`, `"local_weights"`, `"cloud_api"`).
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::OsSystem => "os_system",
            Self::LocalWeights => "local_weights",
            Self::CloudApi => "cloud_api",
        }
    }

    /// Concise human-readable badge for UI pills and CLI tables.
    #[must_use]
    pub const fn display_badge(self) -> &'static str {
        match self {
            Self::OsSystem => "On-Device OS (ANE/NPU)",
            Self::LocalWeights => "Local Weights",
            Self::CloudApi => "Cloud API",
        }
    }

    /// Returns `true` if inference executes strictly on the user's physical device (`OsSystem` or `LocalWeights`).
    ///
    /// Both `OsSystem` and `LocalWeights` satisfy offline execution and `ModelTierSlot::LOCAL_TIERS` (`Tiny`, `Small`, `Large`).
    #[must_use]
    pub const fn executes_on_device(self) -> bool {
        matches!(self, Self::OsSystem | Self::LocalWeights)
    }

    /// Returns `true` if inference requires an external network request (`CloudApi`).
    #[must_use]
    pub const fn requires_network(self) -> bool {
        matches!(self, Self::CloudApi)
    }

    /// Returns `true` if the model consumes `0 B` of resident weight memory inside the `ferrisLM` app process.
    #[must_use]
    pub const fn has_zero_app_ram_overhead(self) -> bool {
        matches!(self, Self::OsSystem | Self::CloudApi)
    }

    /// Infers [`ModelRuntimeFamily`] from a model identifier or catalogue slug.
    #[must_use]
    pub fn from_model_id(raw: &str) -> Self {
        let trimmed = raw.trim();
        if is_os_system_model_id(trimmed) {
            return Self::OsSystem;
        }
        let lower = trimmed.to_ascii_lowercase();
        if lower.starts_with("google/")
            || lower.starts_with("anthropic/")
            || lower.starts_with("openai/")
            || lower.starts_with("open_ai/")
            || lower.starts_with("mistral/")
            || lower.starts_with("openrouter/")
            || lower.starts_with("open_router/")
            || lower.starts_with("groq/")
            || lower.starts_with("deepseek/")
            || lower.starts_with("deep_seek/")
            || lower.starts_with("flm-serve/")
            || lower.starts_with("flm_serve/")
            || lower.starts_with("custom/")
            || lower.starts_with("cloud/")
            || lower.starts_with("remote/")
            || lower.starts_with("http://")
            || lower.starts_with("https://")
            || lower.starts_with("gemini-")
            || lower.starts_with("claude-")
            || lower.starts_with("gpt-")
            || lower.starts_with("o1-")
            || lower.starts_with("o3-")
            || lower.starts_with("o4-")
            || lower.starts_with("mistral-")
            || lower.starts_with("codestral")
        {
            return Self::CloudApi;
        }
        Self::LocalWeights
    }
}

impl fmt::Display for ModelRuntimeFamily {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for ModelRuntimeFamily {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().replace('-', "_").as_str() {
            "os_system" | "os" | "system" | "on_device_os" => Ok(Self::OsSystem),
            "local_weights" | "local" | "weights" => Ok(Self::LocalWeights),
            "cloud_api" | "cloud" | "remote" => Ok(Self::CloudApi),
            other => Err(format!(
                "unknown model runtime family '{other}' (expected os_system, local_weights, or cloud_api)"
            )),
        }
    }
}

/// Built-in OS NPU/ANE system inference provider preset.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default, Serialize, Deserialize,
)]
#[serde(rename_all = "snake_case")]
pub enum OsSystemProviderPreset {
    /// Apple `FoundationModels.framework` (`SystemLanguageModel.default`) on iOS / iPadOS 26+.
    #[default]
    #[serde(alias = "ios_foundation_models", alias = "apple_ios")]
    AppleFoundationModelsIos,
    /// Apple `FoundationModels.framework` (`SystemLanguageModel.default`) on macOS 26+.
    #[serde(alias = "macos_foundation_models", alias = "apple_macos")]
    AppleFoundationModelsMacos,
    /// Google `AICore` / ML Kit `GenAI` (`Gemini Nano`) on Android 14+.
    #[serde(
        alias = "android_aicore_gemini_nano",
        alias = "android_gemini_nano",
        alias = "aicore"
    )]
    AndroidAiCoreGeminiNano,
    /// Browser Built-In Prompt API (`window.ai.languageModel`) on Web / WASM.
    #[serde(alias = "web_built_in_prompt_api", alias = "window_ai")]
    WebBuiltInPromptApi,
}

impl OsSystemProviderPreset {
    /// All canonical OS system provider presets.
    pub const ALL: [Self; 4] = [
        Self::AppleFoundationModelsIos,
        Self::AppleFoundationModelsMacos,
        Self::AndroidAiCoreGeminiNano,
        Self::WebBuiltInPromptApi,
    ];

    /// Canonical `snake_case` identifier matching `flm_train::OsLocalModelRuntimeKind`.
    #[must_use]
    pub const fn runtime_kind_str(self) -> &'static str {
        match self {
            Self::AppleFoundationModelsIos => "ios_foundation_models",
            Self::AppleFoundationModelsMacos => "macos_foundation_models",
            Self::AndroidAiCoreGeminiNano => "android_ai_core_gemini_nano",
            Self::WebBuiltInPromptApi => "web_built_in_prompt_api",
        }
    }

    /// Canonical catalogue ID (`"os/apple-foundation-models"`, `"os/android-gemini-nano"`, etc.).
    #[must_use]
    pub const fn canonical_catalogue_id(self) -> &'static str {
        match self {
            Self::AppleFoundationModelsIos => OS_MODEL_ID_APPLE_IOS,
            Self::AppleFoundationModelsMacos => OS_MODEL_ID_APPLE_MACOS,
            Self::AndroidAiCoreGeminiNano => OS_MODEL_ID_ANDROID_GEMINI_NANO,
            Self::WebBuiltInPromptApi => OS_MODEL_ID_WEB_PROMPT_API,
        }
    }

    /// Human-readable display name for UI model pickers and CLI tables.
    #[must_use]
    pub const fn default_display_name(self) -> &'static str {
        match self {
            Self::AppleFoundationModelsIos => "Apple Intelligence (iOS ANE)",
            Self::AppleFoundationModelsMacos => "Apple Intelligence (macOS ANE)",
            Self::AndroidAiCoreGeminiNano => "Gemini Nano (Android AICore NPU)",
            Self::WebBuiltInPromptApi => "Browser Built-In AI (window.ai)",
        }
    }

    /// Concise provider label (`"Apple FoundationModels (ANE)"`, `"Google AICore (NPU)"`, etc.).
    #[must_use]
    pub const fn provider_label(self) -> &'static str {
        match self {
            Self::AppleFoundationModelsIos | Self::AppleFoundationModelsMacos => {
                "Apple FoundationModels (ANE)"
            }
            Self::AndroidAiCoreGeminiNano => "Google AICore (NPU)",
            Self::WebBuiltInPromptApi => "Browser Prompt API (window.ai)",
        }
    }

    /// Underlying OS daemon / system model identifier.
    #[must_use]
    pub const fn system_model_slug(self) -> &'static str {
        match self {
            Self::AppleFoundationModelsIos | Self::AppleFoundationModelsMacos => {
                "com.apple.foundationmodels.system.default"
            }
            Self::AndroidAiCoreGeminiNano => "com.google.android.aicore.gemini-nano",
            Self::WebBuiltInPromptApi => "window.ai.languageModel",
        }
    }

    /// Default context window in tokens (`4,096`).
    #[must_use]
    pub const fn default_context_window(self) -> u32 {
        DEFAULT_OS_SYSTEM_MODEL_CONTEXT_TOKENS
    }

    /// Parses an [`OsSystemProviderPreset`] from any catalogue ID (`"os/apple-foundation-models"`,
    /// `"os/android-gemini-nano"`) or runtime kind slug.
    #[must_use]
    pub fn from_id_or_slug(raw: &str) -> Option<Self> {
        let lower = raw.trim().to_ascii_lowercase();
        let normalized = lower.strip_prefix("os:").unwrap_or(&lower);
        match normalized {
            OS_MODEL_ID_APPLE_IOS
            | "apple-foundation-models"
            | "ios_foundation_models"
            | "apple_ios"
            | "com.apple.foundationmodels.system.default" => Some(Self::AppleFoundationModelsIos),
            OS_MODEL_ID_APPLE_MACOS
            | "apple-foundation-models-macos"
            | "macos_foundation_models"
            | "apple_macos" => Some(Self::AppleFoundationModelsMacos),
            OS_MODEL_ID_ANDROID_GEMINI_NANO
            | "android-gemini-nano"
            | "gemini-nano"
            | "android_ai_core_gemini_nano"
            | "android_aicore"
            | "com.google.android.aicore.gemini-nano" => Some(Self::AndroidAiCoreGeminiNano),
            OS_MODEL_ID_WEB_PROMPT_API
            | "web-prompt-api"
            | "window.ai"
            | "web_built_in_prompt_api"
            | "window.ai.languagemodel" => Some(Self::WebBuiltInPromptApi),
            _ => None,
        }
    }

    /// Alias for [`Self::from_id_or_slug`].
    #[must_use]
    pub fn from_model_id(raw: &str) -> Option<Self> {
        Self::from_id_or_slug(raw)
    }

    /// Alias for [`Self::provider_label`].
    #[must_use]
    pub const fn display_name(self) -> &'static str {
        self.provider_label()
    }
}

/// Type alias for [`OsSystemProviderPreset`].
pub type OsSystemProvider = OsSystemProviderPreset;

/// Returns `true` if `raw` identifies an on-device OS system model (`os/*`, `os:*`, or a known [`OsSystemProviderPreset`]).
#[must_use]
pub fn is_os_system_model_id(raw: &str) -> bool {
    let trimmed = raw.trim();
    trimmed.starts_with("os/")
        || trimmed.starts_with("os:")
        || OsSystemProviderPreset::from_id_or_slug(trimmed).is_some()
}

/// First-class on-device OS system model entry stored in the unified model catalogue (`[[model_tiers.os_system_models]]`).
///
/// Surfaces Apple `FoundationModels.framework` (`SystemLanguageModel.default` on iOS/macOS) and
/// Google `AICore` (`Gemini Nano` on Android) directly in the model list as zero-RAM (`0 B` app `jetsam`/`lmkd`),
/// zero-storage (`0 B` download) optional alternatives that can be selected for chat or assigned to
/// [`ModelTierSlot::Tiny`] / [`ModelTierSlot::Small`] for instant Pre-Agent Triage routing.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OsSystemModelEntryConfig {
    /// Canonical catalogue identifier (e.g. `"os/apple-foundation-models"` or `"os/android-gemini-nano"`).
    #[serde(default)]
    pub id: String,
    /// Optional user-assigned friendly name.
    #[serde(default)]
    pub display_name: Option<String>,
    /// OS system runtime preset (`AppleFoundationModelsIos`, `AndroidAiCoreGeminiNano`, etc.).
    #[serde(default)]
    pub preset: OsSystemProviderPreset,
    /// Whether this OS system model is enabled in the model catalogue.
    #[serde(default = "default_true")]
    pub enabled: bool,
    /// Optional context window override in tokens (defaults to `4,096`).
    #[serde(default)]
    pub context_window: Option<u32>,
    /// Whether structured tool calling via `@Generable`/JSON schema bridge is enabled (defaults to `true`).
    #[serde(default)]
    pub supports_tools: Option<bool>,
    /// Candidate local tier slots (`Tiny`, `Small`) this OS model is tagged for in catalogue filters.
    #[serde(default)]
    pub candidate_tiers: BTreeSet<ModelTierSlot>,
    /// Functional use-case tags (`GeneralChat`, `ToolUse`).
    #[serde(default)]
    pub use_case_tags: BTreeSet<ModelUseCaseTag>,
}

impl OsSystemModelEntryConfig {
    /// Constructs a canonical [`OsSystemModelEntryConfig`] from an [`OsSystemProviderPreset`].
    #[must_use]
    pub fn from_preset(preset: OsSystemProviderPreset) -> Self {
        let mut candidate_tiers = BTreeSet::new();
        candidate_tiers.insert(ModelTierSlot::Tiny);
        let mut use_case_tags = BTreeSet::new();
        use_case_tags.insert(ModelUseCaseTag::GeneralChat);
        use_case_tags.insert(ModelUseCaseTag::ToolUse);

        Self {
            id: preset.canonical_catalogue_id().to_owned(),
            display_name: Some(preset.default_display_name().to_owned()),
            preset,
            enabled: true,
            context_window: Some(preset.default_context_window()),
            supports_tools: Some(true),
            candidate_tiers,
            use_case_tags,
        }
    }

    /// Returns the default first-class OS system model catalogue entries (`iOS/macOS Apple Intelligence`
    /// and `Android AICore Gemini Nano`).
    #[must_use]
    pub fn default_catalogue_entries() -> Vec<Self> {
        vec![
            Self::from_preset(OsSystemProviderPreset::AppleFoundationModelsIos),
            Self::from_preset(OsSystemProviderPreset::AppleFoundationModelsMacos),
            Self::from_preset(OsSystemProviderPreset::AndroidAiCoreGeminiNano),
        ]
    }

    /// Resolves the canonical catalogue ID (`preset.canonical_catalogue_id()` if `self.id` is empty).
    #[must_use]
    pub fn resolved_id(&self) -> String {
        let trimmed = self.id.trim();
        if trimmed.is_empty() {
            self.preset.canonical_catalogue_id().to_owned()
        } else {
            trimmed.to_owned()
        }
    }

    /// Resolves the user-visible display name.
    #[must_use]
    pub fn resolved_display_name(&self) -> String {
        self.display_name
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map_or_else(
                || self.preset.default_display_name().to_owned(),
                str::to_owned,
            )
    }

    /// Resolves the effective context window in tokens (`4,096` default).
    #[must_use]
    pub fn resolved_context_window(&self) -> u32 {
        self.context_window
            .unwrap_or_else(|| self.preset.default_context_window())
    }

    /// Resolves whether structured tool calling is enabled.
    #[must_use]
    pub const fn resolved_supports_tools(&self) -> bool {
        match self.supports_tools.as_ref() {
            Some(&val) => val,
            None => true,
        }
    }

    /// Resolves the candidate tier slots (`Tiny` if `candidate_tiers` is empty).
    #[must_use]
    pub fn resolved_candidate_tiers(&self) -> BTreeSet<ModelTierSlot> {
        if self.candidate_tiers.is_empty() {
            let mut set = BTreeSet::new();
            set.insert(ModelTierSlot::Tiny);
            set
        } else {
            self.candidate_tiers.clone()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_local_model_status_and_classification() {
        assert_eq!(LocalModelStatus::Ready.as_str(), "ready");
        assert!(LocalModelStatus::Ready.is_runnable());
        assert_eq!(LocalModelStatus::ImportRequired.as_str(), "import required");
        assert!(!LocalModelStatus::ImportRequired.is_runnable());
        assert_eq!(
            format!("{}", LocalModelStatus::ImportRequired),
            "import required"
        );

        assert_eq!(
            classify_weights_status(true, false),
            Some(LocalModelStatus::Ready)
        );
        assert_eq!(
            classify_weights_status(true, true),
            Some(LocalModelStatus::Ready)
        );
        assert_eq!(
            classify_weights_status(false, true),
            Some(LocalModelStatus::ImportRequired)
        );
        assert_eq!(classify_weights_status(false, false), None);
    }
}
