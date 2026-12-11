#![forbid(unsafe_code)]
//! Unified Model Tiers (`[model_tiers]`), First-Class Remote/Cloud Catalogue Entries,
//! Special Use-Case Tagging, and Smart Pre-Agent Scheduler Configuration.

mod cloud_metadata;
mod secret_ref;

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};

pub use self::{cloud_metadata::*, secret_ref::*};
use crate::error::ConfigError;
pub use crate::{
    os_models::{
        DEFAULT_OS_SYSTEM_MODEL_CONTEXT_TOKENS, ModelRuntimeFamily,
        OS_MODEL_ID_ANDROID_GEMINI_NANO, OS_MODEL_ID_APPLE_IOS, OS_MODEL_ID_APPLE_MACOS,
        OS_MODEL_ID_WEB_PROMPT_API, OS_SYSTEM_MODEL_SIZE_TAG, OsSystemModelEntryConfig,
        OsSystemProvider, OsSystemProviderPreset, is_os_system_model_id,
    },
    tiers::{
        self, ActiveTierRoster, CloudProviderPreset, ModelTierSlot, ModelUseCaseTag,
        OrchestratorSubagentMode, TurnCloudPolicy,
    },
};

/// Default maximum retry attempts when a small pre-agent emits malformed structured triage JSON.
pub const DEFAULT_MAX_TRIAGE_RETRIES: u8 = 2;

/// Default context window fallback (`128,000` tokens) for cloud models when neither probed nor specified.
pub const DEFAULT_CLOUD_MODEL_CONTEXT_TOKENS: u32 = 128_000;

/// Canonical UI/picker prefix identifying a registered remote/cloud model identifier.
pub const CLOUD_MODEL_ID_PREFIX: &str = "cloud:";

/// Returns `true` when `raw` begins with the case-insensitive [`CLOUD_MODEL_ID_PREFIX`].
#[must_use]
pub fn has_cloud_model_prefix(raw: &str) -> bool {
    let trimmed = raw.trim();
    trimmed
        .get(..CLOUD_MODEL_ID_PREFIX.len())
        .is_some_and(|prefix| prefix.eq_ignore_ascii_case(CLOUD_MODEL_ID_PREFIX))
}

/// Strips a leading case-insensitive [`CLOUD_MODEL_ID_PREFIX`] and surrounding whitespace.
#[must_use]
pub fn strip_cloud_model_prefix(raw: &str) -> &str {
    let trimmed = raw.trim();
    if has_cloud_model_prefix(trimmed) {
        trimmed
            .get(CLOUD_MODEL_ID_PREFIX.len()..)
            .unwrap_or("")
            .trim()
    } else {
        trimmed
    }
}

const fn default_true() -> bool {
    true
}

const fn default_max_triage_retries() -> u8 {
    DEFAULT_MAX_TRIAGE_RETRIES
}

/// First-class remote/cloud model entry stored in the unified model catalogue (`[[model_tiers.remote_models]]`).
///
/// Instead of toggling a global "Local vs Remote Executor Mode", users add remote endpoints
/// (`Google`, `Anthropic`, `OpenAi`, `Mistral`, `OpenRouter`, `FlmServe`, `Custom`) directly into
/// the model list with their API key, optional friendly name, multimodal capabilities, context window,
/// candidate tier tags (`SmallCloud` / `LargeCloud`), and special use-case tags.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RemoteModelEntryConfig {
    /// Unique model catalogue identifier (e.g. `"{preset}/{remote_model_id}"`).
    /// If empty on creation, automatically derived from `{preset}/{remote_model_id}`.
    #[serde(default)]
    pub id: String,
    /// Optional user-assigned friendly name.
    /// If `None` or empty, defaults to `{host}/{remote_model_id}` (or `{host}{path}`).
    #[serde(default)]
    pub display_name: Option<String>,
    /// Pre-filled provider preset (`Google`, `Anthropic`, `OpenAi`, `Mistral`, `OpenRouter`, `Groq`, `DeepSeek`, `FlmServe`, `Custom`).
    #[serde(default)]
    pub preset: CloudProviderPreset,
    /// Endpoint URL. If empty, automatically resolves to `preset.default_endpoint()`.
    #[serde(default)]
    pub endpoint_url: String,
    /// Explicit provider model identifier configured by the user.
    #[serde(default)]
    pub remote_model_id: String,
    /// Secret reference (`vault:KEY`, `env:VAR`, or `keychain:KEY`) for the API key.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub api_key_ref: Option<RemoteApiKeyRef>,
    /// Legacy read-side direct API key or `env:VAR` string (never serialized to TOML or JSON).
    #[serde(default, skip_serializing)]
    pub api_key: Option<String>,
    /// Context window in tokens (either user-configured or auto-discovered from the provider's `/models` API).
    #[serde(default)]
    pub context_window: Option<u32>,
    /// Whether this remote model supports image/vision inputs.
    #[serde(default)]
    pub supports_vision: Option<bool>,
    /// Whether this remote model supports audio/voice inputs.
    #[serde(default)]
    pub supports_audio: Option<bool>,
    /// Whether this remote model supports video inputs.
    #[serde(default)]
    pub supports_video: Option<bool>,
    /// Whether this remote model supports structured tool/function calling.
    #[serde(default)]
    pub supports_tools: Option<bool>,
    /// Whether this remote model supports extended `<think>` / reasoning tokens.
    #[serde(default)]
    pub supports_thinking: Option<bool>,
    /// Estimated input token price in USD per 1M tokens (for pre-agent trade-off awareness).
    #[serde(default)]
    pub cost_per_m_input_usd: Option<f32>,
    /// Estimated output token price in USD per 1M tokens (for pre-agent trade-off awareness).
    #[serde(default)]
    pub cost_per_m_output_usd: Option<f32>,
    /// Candidate cloud tier slots (`SmallCloud`, `LargeCloud`) this model is tagged for in catalogue filters.
    #[serde(default)]
    pub candidate_tiers: BTreeSet<ModelTierSlot>,
    /// Functional use-case tags (`GeneralChat`, `Coding`, `VisionUnderstanding`, `VoiceRecognition`, `ImageGeneration`, etc.).
    #[serde(default)]
    pub use_case_tags: BTreeSet<ModelUseCaseTag>,
}

impl Eq for RemoteModelEntryConfig {}

impl RemoteModelEntryConfig {
    /// Creates a new [`RemoteModelEntryConfig`] from a provider preset, explicit remote model slug, and optional API key,
    /// populating probed `/v1/models` capabilities when available and leaving unmeasured fields as `None`.
    ///
    /// # Errors
    /// Returns [`ConfigError::InvalidValue`] if `remote_model_id` is empty or whitespace-only.
    pub fn from_preset(
        preset: CloudProviderPreset,
        remote_model_id: impl Into<String>,
        api_key: Option<String>,
        custom_display_name: Option<String>,
    ) -> Result<Self, ConfigError> {
        let model_slug = remote_model_id.into();
        let effective_slug = model_slug.trim().to_owned();
        if effective_slug.is_empty() {
            return Err(ConfigError::InvalidValue {
                key: "model_tiers.remote_models.remote_model_id".to_owned(),
                value: String::new(),
                expected: "an explicit non-empty provider model identifier".to_owned(),
            });
        }
        let endpoint_url = preset.default_endpoint().to_owned();
        let probed = lookup_probed_cloud_model_metadata(preset, &effective_slug);
        let inferred =
            probed.unwrap_or_else(|| infer_known_cloud_model_metadata(preset, &effective_slug));
        let id = format!("{}/{}", preset.as_str(), effective_slug);
        let mut candidate_tiers = BTreeSet::new();
        candidate_tiers.insert(inferred.suggested_tier);
        let use_case_tags = ModelUseCaseTag::derive_default_tags(
            &effective_slug,
            inferred.supports_vision(),
            inferred.supports_audio(),
            inferred.supports_tools,
        );

        Ok(Self {
            id,
            display_name: custom_display_name
                .map(|s| s.trim().to_owned())
                .filter(|s| !s.is_empty()),
            preset,
            endpoint_url,
            remote_model_id: effective_slug,
            api_key_ref: None,
            api_key,
            context_window: probed.map(|m| m.context_window),
            supports_vision: probed.map(|m| m.supports_vision()),
            supports_audio: probed.map(|m| m.supports_audio()),
            supports_video: probed.map(|m| m.supports_video()),
            supports_tools: probed.map(|m| m.supports_tools),
            supports_thinking: probed.map(|m| m.supports_thinking),
            cost_per_m_input_usd: probed.map(|m| m.cost_per_m_input_usd).filter(|&c| c > 0.0),
            cost_per_m_output_usd: probed.map(|m| m.cost_per_m_output_usd).filter(|&c| c > 0.0),
            candidate_tiers,
            use_case_tags,
        })
    }

    /// Resolves the canonical catalogue ID (`"{preset}/{remote_model_id}"` if `self.id` is empty).
    #[must_use]
    pub fn resolved_id(&self) -> String {
        let trimmed = self.id.trim();
        if !trimmed.is_empty() {
            return trimmed.to_owned();
        }
        let slug = self.resolved_remote_model_id();
        if slug.is_empty() {
            String::new()
        } else {
            format!("{}/{slug}", self.preset.as_str())
        }
    }

    /// Resolves the effective endpoint URL (`preset.default_endpoint()` if `self.endpoint_url` is empty).
    #[must_use]
    pub fn resolved_endpoint_url(&self) -> String {
        let trimmed = self.endpoint_url.trim();
        if trimmed.is_empty() {
            self.preset.default_endpoint().to_owned()
        } else {
            trimmed.to_owned()
        }
    }

    /// Returns the trimmed explicit provider model slug (`""` when unconfigured).
    #[must_use]
    pub fn resolved_remote_model_id(&self) -> &str {
        self.remote_model_id.trim()
    }

    /// Resolves the user-visible display name:
    /// returns `self.display_name` if provided, otherwise `{host}/{remote_model_id}` (or `{host}{path}`).
    #[must_use]
    pub fn resolved_display_name(&self) -> String {
        if let Some(name) = self
            .display_name
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            return name.to_owned();
        }
        CloudProviderPreset::fallback_display_name(
            &self.resolved_endpoint_url(),
            self.resolved_remote_model_id(),
        )
    }

    /// Returns `true` if this entry has a configured or resolvable API key (`api_key`, `api_key_ref`, or ambient env).
    #[must_use]
    pub fn has_api_key(&self) -> bool {
        self.has_api_key_with(None)
    }

    /// Returns `true` if this entry has a configured or resolvable API key using an optional [`SecretLookupFn`].
    #[must_use]
    pub fn has_api_key_with(&self, secret_resolver: Option<&SecretLookupFn>) -> bool {
        self.api_key_ref.is_some()
            || self
                .api_key
                .as_deref()
                .is_some_and(|k| !k.trim().is_empty())
            || self.resolve_api_key_with(secret_resolver).is_some()
    }

    /// Resolves the API key from `api_key`, `api_key_ref`, or provider environment variables.
    #[must_use]
    pub fn resolve_api_key(&self) -> Option<String> {
        self.resolve_api_key_with(None)
    }

    /// Returns `true` when implicit fallback to shared preset credentials (`vault:flm_secure_provider_token:<preset>`
    /// or `preset.default_api_key_env_vars()`) is safe for `self.resolved_endpoint_url()` (`[P0-2]`).
    #[must_use]
    fn allows_shared_preset_credential_fallback(&self) -> bool {
        let resolved_url = self.resolved_endpoint_url();
        let Some(endpoint_host) = crate::ssrf::extract_canonical_http_endpoint_host(&resolved_url)
        else {
            return false;
        };
        match self.preset {
            CloudProviderPreset::Custom => false,
            CloudProviderPreset::FlmServe => {
                crate::ssrf::is_loopback_http_endpoint_host(&endpoint_host)
            }
            official => {
                let official_default = official.default_endpoint();
                !official_default.is_empty()
                    && crate::ssrf::extract_canonical_http_endpoint_host(official_default)
                        .is_some_and(|expected_host| endpoint_host == expected_host)
            }
        }
    }

    /// Resolves the API key using an optional [`SecretLookupFn`] (`vault:<wire_key>` / `env:<VAR>`),
    /// checking per-model `vault:flm_remote_model_api_key:<resolved_id>` first when unconfigured and
    /// restricting shared preset credentials strictly to the official provider host (`[P0-2]`).
    #[must_use]
    pub fn resolve_api_key_with(&self, secret_resolver: Option<&SecretLookupFn>) -> Option<String> {
        if let Some(raw) = self
            .api_key
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            return match raw.parse::<RemoteApiKeyRef>() {
                Ok(parsed_ref) => parsed_ref.resolve_with(secret_resolver),
                Err(_literal_secret) => Some(raw.to_owned()),
            };
        }
        if let Some(secret_ref) = &self.api_key_ref {
            return secret_ref.resolve_with(secret_resolver);
        }
        if let Some(resolver) = secret_resolver {
            let resolved_id = self.resolved_id();
            if !resolved_id.is_empty() {
                let model_vault_ref = format!(
                    "{VAULT_REF_PREFIX}{}",
                    remote_model_vault_wire_key(&resolved_id)
                );
                if let Some(val) = resolver(&model_vault_ref) {
                    let trimmed = val.trim();
                    if !trimmed.is_empty() {
                        return Some(trimmed.to_owned());
                    }
                }
            }
        }
        if !self.allows_shared_preset_credential_fallback() {
            return None;
        }
        if let Some(resolver) = secret_resolver {
            let preset_ref = format!(
                "{VAULT_REF_PREFIX}{}",
                provider_preset_vault_wire_key(self.preset.as_str())
            );
            if let Some(val) = resolver(&preset_ref) {
                let trimmed = val.trim();
                if !trimmed.is_empty() {
                    return Some(trimmed.to_owned());
                }
            }
        }
        for env_var in self.preset.default_api_key_env_vars() {
            if let Some(val) =
                RemoteApiKeyRef::Env((*env_var).to_owned()).resolve_with(secret_resolver)
            {
                return Some(val);
            }
        }
        None
    }

    /// Resolves the effective context window in tokens (user override -> live `/v1/models` probe -> 128k default).
    #[must_use]
    pub fn resolved_context_window(&self) -> u32 {
        self.context_window.unwrap_or_else(|| {
            infer_known_cloud_model_metadata(self.preset, self.resolved_remote_model_id())
                .context_window
        })
    }

    /// Resolves whether vision input is supported.
    #[must_use]
    pub fn resolved_supports_vision(&self) -> bool {
        self.supports_vision.unwrap_or_else(|| {
            infer_known_cloud_model_metadata(self.preset, self.resolved_remote_model_id())
                .supports_vision()
        })
    }

    /// Resolves whether audio input is supported.
    #[must_use]
    pub fn resolved_supports_audio(&self) -> bool {
        self.supports_audio.unwrap_or_else(|| {
            infer_known_cloud_model_metadata(self.preset, self.resolved_remote_model_id())
                .supports_audio()
        })
    }

    /// Resolves whether video input is supported.
    #[must_use]
    pub fn resolved_supports_video(&self) -> bool {
        self.supports_video.unwrap_or_else(|| {
            infer_known_cloud_model_metadata(self.preset, self.resolved_remote_model_id())
                .supports_video()
        })
    }

    /// Resolves whether tool calling is supported.
    #[must_use]
    pub fn resolved_supports_tools(&self) -> bool {
        self.supports_tools.unwrap_or_else(|| {
            infer_known_cloud_model_metadata(self.preset, self.resolved_remote_model_id())
                .supports_tools
        })
    }

    /// Resolves whether `<think>` / extended reasoning is supported.
    #[must_use]
    pub fn resolved_supports_thinking(&self) -> bool {
        self.supports_thinking.unwrap_or_else(|| {
            infer_known_cloud_model_metadata(self.preset, self.resolved_remote_model_id())
                .supports_thinking
        })
    }
}

/// User-configured tier & use-case tags for an installed local model checkpoint.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LocalModelTagConfig {
    /// Candidate local tier slots (`Tiny`, `Small`, `Large`) this model is tagged with for filtering.
    #[serde(default)]
    pub candidate_tiers: BTreeSet<ModelTierSlot>,
    /// Special use-case tags (`GeneralChat`, `Coding`, `VoiceRecognition`, `ImageGeneration`, etc.).
    #[serde(default)]
    pub use_case_tags: BTreeSet<ModelUseCaseTag>,
}

/// Policy controlling whether on-device OS system models are included in the unified catalogue.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(from = "bool", into = "bool")]
pub enum OsSystemModelsInclusion {
    /// Include on-device OS system models in the unified catalogue.
    #[default]
    Included,
    /// Exclude on-device OS system models from the unified catalogue.
    Excluded,
}

impl OsSystemModelsInclusion {
    /// Returns `true` when on-device OS system models are included.
    #[must_use]
    pub const fn is_included(self) -> bool {
        matches!(self, Self::Included)
    }
}

impl From<bool> for OsSystemModelsInclusion {
    fn from(enabled: bool) -> Self {
        if enabled {
            Self::Included
        } else {
            Self::Excluded
        }
    }
}

impl From<OsSystemModelsInclusion> for bool {
    fn from(val: OsSystemModelsInclusion) -> Self {
        val.is_included()
    }
}

impl PartialEq<bool> for OsSystemModelsInclusion {
    fn eq(&self, other: &bool) -> bool {
        self.is_included() == *other
    }
}

/// `[model_tiers]` configuration section in `agent.toml`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ModelTiersConfig {
    /// Whether the smart pre-agent tiered scheduler is enabled.
    #[serde(default = "default_true")]
    pub smart_scheduler_enabled: bool,
    /// Default cloud routing policy when the user does not override it on a turn.
    #[serde(default)]
    pub default_cloud_policy: TurnCloudPolicy,
    /// Prefix- & residency-aware orchestrator scheduling mode for spawned subagent waves (`L194.B`).
    #[serde(default)]
    pub orchestrator_subagent_mode: OrchestratorSubagentMode,
    /// When `true` and another local agent is already in flight on an active local model,
    /// batch/coalesce onto that active model's prefill rather than swapping down to `Tiny`.
    #[serde(default = "default_true")]
    pub coalesce_in_flight_prefill: bool,
    /// When `true`, dynamically upgrade execution to a larger local model if it is already
    /// `Active` on the accelerator with free prefill token capacity (`0 ms` weight swap cost).
    #[serde(default = "default_true")]
    pub dynamic_free_prefill_upgrade: bool,
    /// When `true`, an idle turn starts on the local model that is already loaded (if it is in the
    /// roster and satisfies the turn's modality needs) instead of swapping down to `Tiny`.
    /// Avoids load-tiny-then-reload-large churn on memory-constrained devices. `false` restores
    /// the old "spin down to the smallest model when idle" behaviour.
    #[serde(default = "default_true")]
    pub reuse_resident_model: bool,
    /// Maximum number of structured JSON repair retries for the `Tiny` / `Small` pre-agent.
    #[serde(default = "default_max_triage_retries")]
    pub max_triage_retries: u8,
    /// Master toggle controlling whether on-device OS system models are included in the unified catalogue.
    #[serde(default)]
    pub include_os_system_models: OsSystemModelsInclusion,
    /// Optional user overrides or custom configurations for on-device OS system models (`[[model_tiers.os_system_models]]`).
    #[serde(default)]
    pub os_system_models: Vec<OsSystemModelEntryConfig>,
    /// Single active model assigned per [`ModelTierSlot`] (`tiny`, `small`, `large`, `small_cloud`, `large_cloud`).
    #[serde(default)]
    pub active: ActiveTierRoster,
    /// Remote/cloud endpoints registered directly in the unified model catalogue.
    #[serde(default)]
    pub remote_models: Vec<RemoteModelEntryConfig>,
    /// Per-local-model candidate tier and use-case tags.
    #[serde(default)]
    pub local_tags: BTreeMap<String, LocalModelTagConfig>,
    /// Optional designated active model ID per special use-case tag (e.g. `voice_recognition`, `image_generation`).
    #[serde(default)]
    pub special_use_case_active: BTreeMap<ModelUseCaseTag, String>,
    /// Mapping from specialist subagent role (`"explore"`, `"coder"`, `"plan"`, `"verifier"`, `"reviewer"`)
    /// to its assigned [`ModelTierSlot`] (`tiny`, `small`, `large`, `small_cloud`, `large_cloud`).
    #[serde(
        default = "default_subagent_role_tiers",
        deserialize_with = "deserialize_subagent_role_tiers"
    )]
    pub subagent_role_tiers: BTreeMap<String, ModelTierSlot>,
}

/// Default specialist subagent role-to-tier routing table.
#[must_use]
pub fn default_subagent_role_tiers() -> BTreeMap<String, ModelTierSlot> {
    use crate::patch::validation::SubagentRole;
    SubagentRole::ALL
        .iter()
        .map(|role| (role.slug().to_owned(), role.default_tier()))
        .collect()
}

fn sanitize_subagent_role_tiers(
    raw: BTreeMap<String, ModelTierSlot>,
) -> BTreeMap<String, ModelTierSlot> {
    use crate::patch::validation::{CANONICAL_SUBAGENT_ROLES, SubagentRole};
    let mut map = default_subagent_role_tiers();
    let mut explicit_canonicals = BTreeSet::new();
    for (raw_key, slot) in &raw {
        let lower = raw_key.trim().to_ascii_lowercase();
        if CANONICAL_SUBAGENT_ROLES.contains(&lower.as_str()) {
            explicit_canonicals.insert(lower.clone());
            map.insert(lower, *slot);
        }
    }
    for (raw_key, slot) in raw {
        let lower = raw_key.trim().to_ascii_lowercase();
        if CANONICAL_SUBAGENT_ROLES.contains(&lower.as_str()) {
            continue;
        }
        if let Some(canonical) = SubagentRole::from_role_or_alias(&lower) {
            if !explicit_canonicals.contains(canonical.slug()) {
                map.insert(canonical.slug().to_owned(), slot);
            }
        } else {
            tracing::warn!(
                role = %raw_key,
                "dropping unknown subagent_role_tiers entry during config load"
            );
        }
    }
    map
}

fn deserialize_subagent_role_tiers<'de, D>(
    deserializer: D,
) -> Result<BTreeMap<String, ModelTierSlot>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let raw: BTreeMap<String, ModelTierSlot> = Deserialize::deserialize(deserializer)?;
    Ok(sanitize_subagent_role_tiers(raw))
}

impl Default for ModelTiersConfig {
    fn default() -> Self {
        Self {
            smart_scheduler_enabled: true,
            default_cloud_policy: TurnCloudPolicy::Auto,
            orchestrator_subagent_mode: OrchestratorSubagentMode::Auto,
            coalesce_in_flight_prefill: true,
            dynamic_free_prefill_upgrade: true,
            reuse_resident_model: true,
            max_triage_retries: DEFAULT_MAX_TRIAGE_RETRIES,
            include_os_system_models: OsSystemModelsInclusion::Included,
            os_system_models: Vec::new(),
            active: ActiveTierRoster::default(),
            remote_models: Vec::new(),
            local_tags: BTreeMap::new(),
            special_use_case_active: BTreeMap::new(),
            subagent_role_tiers: default_subagent_role_tiers(),
        }
    }
}

impl ModelTiersConfig {
    /// Returns `true` if `self` matches [`Self::default()`].
    #[must_use]
    pub fn is_default(&self) -> bool {
        *self == Self::default()
    }

    /// Rejects any literal non-reference `api_key` in `[[model_tiers.remote_models]]` on write/override
    /// paths (`RawTomlOverride`, `from_key_value("raw_toml", ...)`), allowing only `env:...`, `vault:...`,
    /// `keychain:...`, or empty strings (`[P1-3]`).
    ///
    /// # Errors
    /// Returns [`ConfigError::RawSecretLiteralForbidden`] or [`ConfigError::MalformedSecretRef`]
    /// if a non-reference literal secret is present.
    pub fn validate_no_raw_secret_literals(&self) -> Result<(), ConfigError> {
        for (idx, remote) in self.remote_models.iter().enumerate() {
            if let Some(raw) = remote
                .api_key
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
            {
                raw.parse::<RemoteApiKeyRef>().map_err(|err| match err {
                    ConfigError::RawSecretLiteralForbidden { .. } => {
                        ConfigError::RawSecretLiteralForbidden {
                            key: format!("model_tiers.remote_models[{idx}].api_key"),
                        }
                    }
                    other => other,
                })?;
            }
        }
        Ok(())
    }

    /// Validates that `active` tier slots obey locality rules (`Tiny`/`Small`/`Large` are local;
    /// `SmallCloud`/`LargeCloud` reference registered `remote_models`).
    ///
    /// # Errors
    /// Returns [`ConfigError::InvalidValue`] if a remote model is placed in a local tier slot or vice versa.
    pub fn validate(&self) -> Result<(), ConfigError> {
        for (idx, remote) in self.remote_models.iter().enumerate() {
            if remote.resolved_remote_model_id().is_empty() {
                return Err(ConfigError::InvalidValue {
                    key: format!("model_tiers.remote_models[{idx}].remote_model_id"),
                    value: String::new(),
                    expected: "an explicit non-empty provider model identifier".to_owned(),
                });
            }
            if remote.resolved_endpoint_url().trim().is_empty() {
                return Err(ConfigError::InvalidValue {
                    key: format!("model_tiers.remote_models[{idx}].endpoint_url"),
                    value: remote.endpoint_url.clone(),
                    expected: "an explicit non-empty HTTP/HTTPS endpoint URL".to_owned(),
                });
            }
        }
        let remote_ids: BTreeSet<String> = self
            .remote_models
            .iter()
            .map(|r| r.resolved_id().to_ascii_lowercase())
            .collect();

        for local_slot in ModelTierSlot::LOCAL_TIERS {
            if let Some(model_id) = self.active.get(local_slot) {
                let normalized = strip_cloud_model_prefix(model_id);
                if has_cloud_model_prefix(model_id)
                    || remote_ids.contains(&normalized.to_ascii_lowercase())
                {
                    return Err(ConfigError::InvalidValue {
                        key: format!("model_tiers.active.{local_slot}"),
                        value: model_id.to_owned(),
                        expected: "a local checkpoint model ID (not a remote endpoint)".to_owned(),
                    });
                }
            }
        }
        Ok(())
    }

    /// Finds a registered [`RemoteModelEntryConfig`] by its catalogue ID or remote model slug,
    /// stripping any leading case-insensitive `cloud:` prefix.
    #[must_use]
    pub fn find_remote_model(&self, id_or_slug: &str) -> Option<&RemoteModelEntryConfig> {
        let needle = strip_cloud_model_prefix(id_or_slug);
        if needle.is_empty() {
            return None;
        }
        self.remote_models.iter().find(|entry| {
            entry.resolved_id().eq_ignore_ascii_case(needle)
                || entry
                    .resolved_remote_model_id()
                    .eq_ignore_ascii_case(needle)
        })
    }

    /// Upserts a [`RemoteModelEntryConfig`] into `remote_models` and optionally assigns it as the
    /// active model for a cloud tier (`SmallCloud` or `LargeCloud`), deduplicating any duplicate
    /// canonical entries in place.
    ///
    /// # Errors
    /// Returns an error string if `remote_model_id` is empty or `assign_active_tier` is a local slot (`Tiny`, `Small`, `Large`).
    pub fn upsert_remote_model(
        &mut self,
        mut entry: RemoteModelEntryConfig,
        assign_active_tier: Option<ModelTierSlot>,
    ) -> Result<String, String> {
        if entry.resolved_remote_model_id().is_empty() {
            return Err(
                "remote_model_id must not be empty; specify an explicit provider model identifier"
                    .to_owned(),
            );
        }
        let resolved_id = entry.resolved_id();
        entry.id.clone_from(&resolved_id);
        if let Some(slot) = assign_active_tier {
            self.active
                .set_active(slot, Some(resolved_id.clone()), true)?;
            entry.candidate_tiers.insert(slot);
        }
        let matching_indices: Vec<usize> = self
            .remote_models
            .iter()
            .enumerate()
            .filter_map(|(idx, r)| {
                r.resolved_id()
                    .eq_ignore_ascii_case(&resolved_id)
                    .then_some(idx)
            })
            .collect();
        if let Some((&first_idx, rest)) = matching_indices.split_first() {
            if let Some(existing) = self.remote_models.get_mut(first_idx) {
                *existing = entry;
            }
            for &dup_idx in rest.iter().rev() {
                self.remote_models.remove(dup_idx);
            }
        } else {
            self.remote_models.push(entry);
        }
        Ok(resolved_id)
    }

    /// Removes a remote model by ID (stripping any leading `cloud:` prefix) and clears any `active` cloud tier slot pointing to it.
    pub fn remove_remote_model(&mut self, id: &str) -> bool {
        let needle = strip_cloud_model_prefix(id);
        if needle.is_empty() {
            return false;
        }
        let before = self.remote_models.len();
        self.remote_models
            .retain(|r| !r.resolved_id().eq_ignore_ascii_case(needle));
        let removed = self.remote_models.len() < before;
        if removed {
            if self
                .active
                .small_cloud
                .as_deref()
                .is_some_and(|s| strip_cloud_model_prefix(s).eq_ignore_ascii_case(needle))
            {
                self.active.small_cloud = None;
            }
            if self
                .active
                .large_cloud
                .as_deref()
                .is_some_and(|s| strip_cloud_model_prefix(s).eq_ignore_ascii_case(needle))
            {
                self.active.large_cloud = None;
            }
        }
        removed
    }

    /// Returns the effective list of enabled [`OsSystemModelEntryConfig`] entries for the unified catalogue.
    ///
    /// Merges `OsSystemModelEntryConfig::default_catalogue_entries()` with any user overrides in
    /// `self.os_system_models` and filters to `entry.enabled == true`.
    #[must_use]
    pub fn effective_os_system_models(&self) -> Vec<OsSystemModelEntryConfig> {
        if !self.include_os_system_models.is_included() {
            return Vec::new();
        }
        let mut entries = OsSystemModelEntryConfig::default_catalogue_entries();
        for custom in &self.os_system_models {
            let custom_id = custom.resolved_id();
            if let Some(existing) = entries.iter_mut().find(|e| {
                e.resolved_id().eq_ignore_ascii_case(&custom_id) || e.preset == custom.preset
            }) {
                *existing = custom.clone();
            } else {
                entries.push(custom.clone());
            }
        }
        entries.into_iter().filter(|e| e.enabled).collect()
    }

    /// Finds an [`OsSystemModelEntryConfig`] by catalogue ID or preset slug.
    #[must_use]
    pub fn find_os_system_model(&self, id_or_slug: &str) -> Option<OsSystemModelEntryConfig> {
        if !self.include_os_system_models.is_included() {
            return None;
        }
        let needle = id_or_slug.trim();
        if let Some(found) = self.os_system_models.iter().find(|e| {
            e.resolved_id().eq_ignore_ascii_case(needle)
                || e.preset.runtime_kind_str().eq_ignore_ascii_case(needle)
        }) {
            return found.enabled.then(|| found.clone());
        }
        OsSystemProviderPreset::from_id_or_slug(needle).map(OsSystemModelEntryConfig::from_preset)
    }

    /// Upserts or toggles an [`OsSystemModelEntryConfig`] in `self.os_system_models`.
    ///
    /// # Errors
    /// Returns an error string if `id_or_slug` does not match a known [`OsSystemProviderPreset`]
    /// or if clearing the active slot fails.
    pub fn set_os_system_model_enabled(
        &mut self,
        id_or_slug: &str,
        enabled: bool,
    ) -> Result<String, String> {
        let Some(preset) = OsSystemProviderPreset::from_id_or_slug(id_or_slug) else {
            return Err(format!("unknown OS system model identifier '{id_or_slug}'"));
        };
        let canonical_id = preset.canonical_catalogue_id().to_owned();
        let matching_indices: Vec<usize> = self
            .os_system_models
            .iter()
            .enumerate()
            .filter_map(|(idx, e)| {
                (e.preset == preset || e.resolved_id().eq_ignore_ascii_case(&canonical_id))
                    .then_some(idx)
            })
            .collect();
        if let Some((&first_idx, rest)) = matching_indices.split_first() {
            if let Some(existing) = self.os_system_models.get_mut(first_idx) {
                existing.enabled = enabled;
            }
            for &dup_idx in rest.iter().rev() {
                self.os_system_models.remove(dup_idx);
            }
        } else {
            let mut entry = OsSystemModelEntryConfig::from_preset(preset);
            entry.enabled = enabled;
            self.os_system_models.push(entry);
        }
        if !enabled {
            for slot in ModelTierSlot::LOCAL_TIERS {
                if self.active.get(slot).is_some_and(|m| {
                    m.trim().eq_ignore_ascii_case(&canonical_id)
                        || OsSystemProviderPreset::from_id_or_slug(m) == Some(preset)
                }) {
                    self.active.set_active(slot, None, false)?;
                }
            }
        }
        Ok(canonical_id)
    }

    /// Classifies any model ID into its canonical [`ModelRuntimeFamily`] (`OsSystem`, `LocalWeights`, or `CloudApi`).
    #[must_use]
    pub fn classify_model_runtime_family(&self, id_or_slug: &str) -> ModelRuntimeFamily {
        if self.find_os_system_model(id_or_slug).is_some()
            || OsSystemProviderPreset::from_id_or_slug(id_or_slug).is_some()
        {
            ModelRuntimeFamily::OsSystem
        } else if self.find_remote_model(id_or_slug).is_some() {
            ModelRuntimeFamily::CloudApi
        } else {
            ModelRuntimeFamily::LocalWeights
        }
    }

    /// Assigns a [`ModelTierSlot`] (`Tiny`, `Small`, `Large`, `SmallCloud`, `LargeCloud`) to a specialist subagent role.
    pub fn set_subagent_role_tier(&mut self, role: &str, tier: ModelTierSlot) {
        if let Some(canonical) = crate::patch::validation::SubagentRole::from_role_or_alias(role) {
            self.subagent_role_tiers
                .insert(canonical.slug().to_owned(), tier);
        }
    }

    /// Resolves the assigned [`ModelTierSlot`] for a specialist subagent `role`, falling back to canonical role defaults.
    #[must_use]
    pub fn subagent_tier_for_role(&self, role: &str) -> ModelTierSlot {
        let normalized = role.trim().to_ascii_lowercase();
        if let Some(&slot) = self.subagent_role_tiers.get(&normalized) {
            return slot;
        }
        if let Some(canonical) =
            crate::patch::validation::SubagentRole::from_role_or_alias(&normalized)
        {
            if let Some(&slot) = self.subagent_role_tiers.get(canonical.slug()) {
                return slot;
            }
            return canonical.default_tier();
        }
        ModelTierSlot::Small
    }

    /// Resolves both the [`ModelTierSlot`] and the currently active model ID (if any) for a specialist subagent `role`.
    #[must_use]
    pub fn resolve_model_for_subagent_role(&self, role: &str) -> (ModelTierSlot, Option<&str>) {
        let slot = self.subagent_tier_for_role(role);
        (slot, self.active.get(slot))
    }

    /// Tags `model_id` with a specific size tier (`Tiny`, `Small`, `Large`, `SmallCloud`, `LargeCloud`),
    /// enforcing local-vs-cloud locality and updating `local_tags` or `remote_models` accordingly.
    ///
    /// # Errors
    /// Returns an error string if a local/OS model is tagged with a cloud tier or vice versa.
    pub fn set_model_size_tier_tag(
        &mut self,
        model_id: &str,
        tier: ModelTierSlot,
    ) -> Result<(), String> {
        let trimmed = model_id.trim();
        if trimmed.is_empty() {
            return Err("model_id cannot be empty".to_owned());
        }
        let family = self.classify_model_runtime_family(trimmed);
        let is_cloud_model = family == ModelRuntimeFamily::CloudApi
            || ModelRuntimeFamily::from_model_id(trimmed) == ModelRuntimeFamily::CloudApi
            || has_cloud_model_prefix(trimmed);
        if is_cloud_model && tier.is_local() {
            return Err(format!(
                "cannot tag cloud model '{trimmed}' with local size tier '{tier}'"
            ));
        }
        if !is_cloud_model && tier.is_cloud() {
            return Err(format!(
                "cannot tag local/OS model '{trimmed}' with cloud size tier '{tier}'"
            ));
        }
        let lookup_key = strip_cloud_model_prefix(trimmed);
        let mut updated_remote = false;
        if !lookup_key.is_empty() {
            for remote in &mut self.remote_models {
                if remote.resolved_id().eq_ignore_ascii_case(lookup_key)
                    || remote
                        .resolved_remote_model_id()
                        .eq_ignore_ascii_case(lookup_key)
                {
                    remote.candidate_tiers.clear();
                    remote.candidate_tiers.insert(tier);
                    updated_remote = true;
                }
            }
        }
        if !updated_remote {
            if is_cloud_model {
                return Err(format!(
                    "cloud model '{trimmed}' is not registered in model_tiers.remote_models"
                ));
            }
            let tag_cfg = self.local_tags.entry(trimmed.to_owned()).or_default();
            tag_cfg.candidate_tiers.clear();
            tag_cfg.candidate_tiers.insert(tier);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests;
