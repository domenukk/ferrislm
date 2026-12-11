//! System prompts, sampling configurations, tool allowances, and preset catalogue.

use std::collections::HashMap;

use flm_agent::ToolName;
use serde::{Deserialize, Serialize};

use crate::types::PresetId;

/// Preconfigured execution profile defining prompt templates, sampling hyper-parameters, and tool policies.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Preset {
    /// Unique identifier for this preset.
    pub id: PresetId,
    /// User-visible display name.
    pub name: String,
    /// System prompt template.
    pub system_prompt: String,
    /// Generation temperature.
    pub temperature: f32,
    /// Nucleus sampling top-p threshold.
    pub top_p: f32,
    /// Maximum tokens to generate per turn.
    pub max_tokens: Option<u32>,
    /// List of tools enabled for this preset.
    pub enabled_tools: Vec<ToolName>,
    /// Whether explicit reasoning output is expected.
    pub thinking_enabled: bool,
    /// Tri-state/quad-state thinking mode (`Auto`, `On`, `Compact`, `Off`).
    #[serde(default)]
    pub thinking_mode: crate::types::ThinkingMode,
    /// Optional target model identifier to execute against.
    #[serde(default)]
    pub model: Option<String>,
    /// Optional higher-tier reasoning advisor model (`L78.B.1`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub advisor_model: Option<flm_config::ModelRef>,
    /// Maximum tool execution steps allowed per turn.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_steps: Option<u32>,
    /// Optional repetition penalty override (`L114.B.2`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub repetition_penalty: Option<f32>,
    /// Optional top-k sampling limit (`L114.B.2`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub top_k: Option<u32>,
    /// Optional min-p sampling cutoff (`L114.B.2`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_p: Option<f32>,
}

const PRESET_NAME_ASSISTANT: &str = "Assistant";
const PRESET_SEP_HYPHEN: char = '-';
const PRESET_SEP_UNDERSCORE: char = '_';
const PRESET_SEP_HYPHEN_STR: &str = "-";
const PRESET_SEP_UNDERSCORE_STR: &str = "_";

impl Preset {
    /// Returns the built-in default general assistant preset.
    #[must_use]
    pub fn default_assistant() -> Self {
        Self {
            id: PresetId::assistant(),
            name: PRESET_NAME_ASSISTANT.to_owned(),
            system_prompt: flm_agent::prompts::render_persona_system_prompt(
                flm_agent::prompts::PersonaKind::HelpfulAssistant,
                flm_agent::prompts::PersonaVerbosity::Balanced,
                flm_agent::prompts::PersonaTone::Friendly,
            ),
            temperature: 0.3,
            top_p: 0.9,
            max_tokens: Some(4096),
            enabled_tools: Vec::new(),
            thinking_enabled: false,
            thinking_mode: crate::types::ThinkingMode::Auto,
            model: None,
            advisor_model: None,
            max_steps: None,
            repetition_penalty: None,
            top_k: Some(40),
            min_p: Some(0.1),
        }
    }

    /// Builds a live [`Preset`] from a declarative `[agents.<slug>]` [`flm_config::AgentProfileConfig`].
    #[must_use]
    pub fn from_agent_profile(id: &PresetId, profile: &flm_config::AgentProfileConfig) -> Self {
        let base = Self::default_assistant();
        let display_name = {
            let trimmed = profile.name.trim();
            if trimmed.is_empty() {
                id.as_str().to_owned()
            } else {
                trimmed.to_owned()
            }
        };
        let system_prompt = profile
            .system_prompt
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_owned)
            .or_else(|| {
                let desc = profile.description.trim();
                (!desc.is_empty()).then(|| desc.to_owned())
            })
            .unwrap_or(base.system_prompt);
        let (thinking_enabled, thinking_mode) = match profile.thinking_budget {
            Some(budget) if budget > 0 => (true, crate::types::ThinkingMode::On),
            Some(0) => (false, crate::types::ThinkingMode::Off),
            _ => (base.thinking_enabled, base.thinking_mode),
        };
        let model = profile
            .model
            .as_deref()
            .map(str::trim)
            .filter(|m| !m.is_empty())
            .map(str::to_owned);
        let enabled_tools = profile
            .allowed_tools
            .iter()
            .map(|t| ToolName::new(t.clone()))
            .collect();
        Self {
            id: id.clone(),
            name: display_name,
            system_prompt,
            temperature: profile.temperature.unwrap_or(base.temperature),
            top_p: profile.top_p.unwrap_or(base.top_p),
            max_tokens: profile.max_tokens.or(base.max_tokens),
            enabled_tools,
            thinking_enabled,
            thinking_mode,
            model,
            advisor_model: None,
            max_steps: profile.max_steps,
            repetition_penalty: None,
            top_k: base.top_k,
            min_p: base.min_p,
        }
    }

    /// Sets the higher-tier advisor model on this preset (`L78.B.1`).
    #[must_use]
    pub fn with_advisor_model(mut self, advisor_model: flm_config::ModelRef) -> Self {
        self.advisor_model = Some(advisor_model);
        self
    }

    /// Sets the maximum tool execution steps per turn.
    #[must_use]
    pub const fn with_max_steps(mut self, max_steps: u32) -> Self {
        self.max_steps = Some(max_steps);
        self
    }

    /// Sets an explicit repetition penalty override on this preset (`L114.B.2`).
    #[must_use]
    pub const fn with_repetition_penalty(mut self, repetition_penalty: f32) -> Self {
        self.repetition_penalty = Some(repetition_penalty);
        self
    }

    /// Sets an explicit top-k sampling limit on this preset (`L114.B.2`).
    #[must_use]
    pub const fn with_top_k(mut self, top_k: u32) -> Self {
        self.top_k = Some(top_k);
        self
    }

    /// Sets an explicit min-p sampling cutoff on this preset (`L114.B.2`).
    #[must_use]
    pub const fn with_min_p(mut self, min_p: f32) -> Self {
        self.min_p = Some(min_p);
        self
    }

    /// Computes the unique config fingerprint for this preset and model.
    #[must_use]
    pub fn fingerprint(&self, model_id: &str) -> flm_common::ConfigFingerprint {
        const FNV_FIELD_SEPARATOR: u8 = 0xFF;
        fn fnv1a_byte(mut hash: u64, byte: u8) -> u64 {
            hash ^= u64::from(byte);
            hash.wrapping_mul(flm_common::FNV_PRIME_64)
        }
        fn fnv1a_bytes(mut hash: u64, bytes: &[u8]) -> u64 {
            for &b in bytes {
                hash = fnv1a_byte(hash, b);
            }
            hash
        }

        let mut prompt_hash = flm_common::FNV_OFFSET_BASIS_64;
        prompt_hash = fnv1a_bytes(prompt_hash, self.system_prompt.as_bytes());
        prompt_hash = fnv1a_byte(prompt_hash, FNV_FIELD_SEPARATOR);
        if let Some(ref m) = self.model {
            prompt_hash = fnv1a_bytes(prompt_hash, m.as_bytes());
        }
        prompt_hash = fnv1a_byte(prompt_hash, FNV_FIELD_SEPARATOR);
        prompt_hash = fnv1a_byte(prompt_hash, u8::from(self.thinking_enabled));
        let mode_byte = match self.thinking_mode {
            crate::types::ThinkingMode::Auto => 0,
            crate::types::ThinkingMode::On => 1,
            crate::types::ThinkingMode::Off => 2,
            crate::types::ThinkingMode::Compact => 3,
        };
        prompt_hash = fnv1a_byte(prompt_hash, mode_byte);
        for tool in &self.enabled_tools {
            prompt_hash = fnv1a_byte(prompt_hash, FNV_FIELD_SEPARATOR);
            prompt_hash = fnv1a_bytes(prompt_hash, tool.as_str().as_bytes());
        }
        let max_ctx = self.max_tokens.unwrap_or(4096) as usize;
        flm_common::ConfigFingerprint::from_preset(model_id, self.id.as_str(), prompt_hash, max_ctx)
    }
}

/// Registry managing built-in and user-defined presets.
#[derive(Debug, Clone)]
pub struct PresetRegistry {
    presets: HashMap<PresetId, Preset>,
}

impl PresetRegistry {
    /// Creates a registry initialized with the default built-in `assistant` preset.
    #[must_use]
    pub fn with_defaults() -> Self {
        let mut presets = HashMap::new();
        let assistant = Preset::default_assistant();
        presets.insert(assistant.id.clone(), assistant);

        Self { presets }
    }

    /// Registers or updates a preset.
    pub fn register(&mut self, preset: Preset) {
        self.presets.insert(preset.id.clone(), preset);
    }

    fn resolve_alias_key(&self, id: &PresetId) -> Option<PresetId> {
        let raw = id.as_str().trim();
        if raw.is_empty() {
            return None;
        }
        if raw != id.as_str() {
            let trimmed = PresetId::new(raw);
            if self.presets.contains_key(&trimmed) {
                return Some(trimmed);
            }
        }
        if raw.contains(PRESET_SEP_UNDERSCORE) {
            let hyphenated =
                PresetId::new(raw.replace(PRESET_SEP_UNDERSCORE, PRESET_SEP_HYPHEN_STR));
            if self.presets.contains_key(&hyphenated) {
                return Some(hyphenated);
            }
        }
        if raw.contains(PRESET_SEP_HYPHEN) {
            let underscored =
                PresetId::new(raw.replace(PRESET_SEP_HYPHEN, PRESET_SEP_UNDERSCORE_STR));
            if self.presets.contains_key(&underscored) {
                return Some(underscored);
            }
        }
        let lower = raw.to_ascii_lowercase();
        let lower_hyphen = lower.replace(PRESET_SEP_UNDERSCORE, PRESET_SEP_HYPHEN_STR);
        let lower_under = lower.replace(PRESET_SEP_HYPHEN, PRESET_SEP_UNDERSCORE_STR);
        self.presets
            .keys()
            .find(|k| {
                let k_str = k.as_str();
                k_str.eq_ignore_ascii_case(&lower)
                    || k_str.eq_ignore_ascii_case(&lower_hyphen)
                    || k_str.eq_ignore_ascii_case(&lower_under)
            })
            .cloned()
    }

    /// Fetches a preset by ID, resolving hyphen/underscore aliases (`thinking_on` <-> `thinking-on`).
    #[must_use]
    pub fn get(&self, id: &PresetId) -> Option<&Preset> {
        if let Some(exact) = self.presets.get(id) {
            return Some(exact);
        }
        let alias = self.resolve_alias_key(id)?;
        self.presets.get(&alias)
    }

    /// Fetches a mutable reference to a preset by ID, resolving hyphen/underscore aliases.
    pub fn get_mut(&mut self, id: &PresetId) -> Option<&mut Preset> {
        if self.presets.contains_key(id) {
            return self.presets.get_mut(id);
        }
        let alias = self.resolve_alias_key(id)?;
        self.presets.get_mut(&alias)
    }

    /// Lists all registered presets.
    #[must_use]
    pub fn list(&self) -> Vec<Preset> {
        self.presets.values().cloned().collect()
    }
}

impl Default for PresetRegistry {
    fn default() -> Self {
        Self::with_defaults()
    }
}
