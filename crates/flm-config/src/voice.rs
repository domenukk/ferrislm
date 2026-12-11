#![forbid(unsafe_code)]
//! Voice, Speech-to-Text (host `speech_to_text` plugin), and Text-to-Speech (`flutter_tts`)
//! configuration schema and roundtrip UI config patch types for `FlmConfig` (`agent.toml`).

use std::{fmt, str::FromStr};

use serde::{Deserialize, Serialize};

use crate::{error::ConfigError, schema::FlmConfig, store::ConfigStoreDescription};

/// Canonical string value for [`TtsResponseMode::WhenInputWasStt`].
pub const TTS_MODE_WHEN_INPUT_WAS_STT_STR: &str = "when_input_was_stt";

/// Canonical string value for [`TtsResponseMode::AlwaysEnabled`].
pub const TTS_MODE_ALWAYS_ENABLED_STR: &str = "always_enabled";

/// Canonical string value for [`TtsResponseMode::AlwaysDisabled`].
pub const TTS_MODE_ALWAYS_DISABLED_STR: &str = "always_disabled";

/// Policy controlling when assistant responses are spoken aloud via Text-to-Speech (`flutter_tts`).
///
/// Defaults to [`TtsResponseMode::WhenInputWasStt`] so TTS only activates automatically when the
/// user's turn input originated from Speech-to-Text (`InputProvenance::SpeechToText`).
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize, Default,
)]
#[serde(rename_all = "snake_case")]
pub enum TtsResponseMode {
    /// Default: Only speak assistant responses automatically when the user's prompt was recorded
    /// or transcribed via Speech-to-Text (`STT`). Keyboard-typed turns remain silent.
    #[default]
    WhenInputWasStt,
    /// Speak all assistant responses aloud regardless of whether input was typed or spoken.
    AlwaysEnabled,
    /// Never automatically speak assistant responses (even when input was via Speech-to-Text).
    AlwaysDisabled,
}

impl TtsResponseMode {
    /// Returns the canonical TOML string representation of this mode.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::WhenInputWasStt => TTS_MODE_WHEN_INPUT_WAS_STT_STR,
            Self::AlwaysEnabled => TTS_MODE_ALWAYS_ENABLED_STR,
            Self::AlwaysDisabled => TTS_MODE_ALWAYS_DISABLED_STR,
        }
    }

    /// Evaluates whether the assistant response for a turn should be automatically spoken aloud
    /// given whether the user's prompt came from Speech-to-Text (`input_was_stt`).
    #[must_use]
    pub const fn should_auto_speak(self, input_was_stt: bool) -> bool {
        match self {
            Self::WhenInputWasStt => input_was_stt,
            Self::AlwaysEnabled => true,
            Self::AlwaysDisabled => false,
        }
    }
}

impl fmt::Display for TtsResponseMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for TtsResponseMode {
    type Err = ConfigError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            TTS_MODE_WHEN_INPUT_WAS_STT_STR | "stt_only" | "only_when_stt" => {
                Ok(Self::WhenInputWasStt)
            }
            TTS_MODE_ALWAYS_ENABLED_STR | "always" | "enabled" => Ok(Self::AlwaysEnabled),
            TTS_MODE_ALWAYS_DISABLED_STR | "never" | "disabled" => Ok(Self::AlwaysDisabled),
            other => Err(ConfigError::InvalidValue {
                key: "voice.tts_response_mode".to_owned(),
                value: other.to_owned(),
                expected: "'when_input_was_stt', 'always_enabled', or 'always_disabled'".to_owned(),
            }),
        }
    }
}

/// `[voice]` configuration section in `agent.toml`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct VoiceConfig {
    /// Policy governing when assistant replies are read aloud by TTS (`when_input_was_stt` by default).
    #[serde(default)]
    pub tts_response_mode: TtsResponseMode,
    /// Whether Speech-to-Text inputs automatically prepend `<SYSTEM>` phonetic/homophone guidance.
    #[serde(default = "default_true")]
    pub stt_inject_system_phonetic_tag: bool,
    /// Whether starting a new microphone recording immediately stops any in-progress TTS speech.
    #[serde(default = "default_true")]
    pub barge_in_interrupt_tts: bool,
}

const fn default_true() -> bool {
    true
}

impl Default for VoiceConfig {
    fn default() -> Self {
        Self {
            tts_response_mode: TtsResponseMode::WhenInputWasStt,
            stt_inject_system_phonetic_tag: true,
            barge_in_interrupt_tts: true,
        }
    }
}

/// Single provenance entry returned to the UI Config Overview for a resolved key.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ConfigProvenanceItem {
    /// Dotted configuration key path (e.g. `"voice.tts_response_mode"`).
    pub key: String,
    /// Active precedence layer name (`"default"`, `"user"`, `"workspace"`, `"env"`, `"cli"`).
    pub layer: String,
    /// Source path or environment variable name, if applicable.
    #[serde(default)]
    pub source: Option<String>,
    /// Source path or environment variable name detail, if applicable.
    #[serde(default)]
    pub source_detail: Option<String>,
}

impl FlmConfig {
    /// Return a formatted display string for a dotted key path (`key`), if scalar or representable.
    #[must_use]
    pub fn get_key_display(&self, key: &str) -> Option<String> {
        let Ok(val) = serde_json::to_value(self) else {
            return None;
        };
        let mut cur = &val;
        for part in key.split('.') {
            cur = cur.get(part)?;
        }
        match cur {
            serde_json::Value::String(s) => Some(s.clone()),
            serde_json::Value::Bool(b) => Some(b.to_string()),
            serde_json::Value::Number(n) => Some(n.to_string()),
            serde_json::Value::Null => Some("null".to_owned()),
            _ => None,
        }
    }
}

/// Canonical Rust-resolved configuration snapshot sent up to the UI Config Overview.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ConfigOverviewSnapshot {
    /// Fully resolved and validated `FlmConfig` parsed in Rust.
    pub config: FlmConfig,
    /// Pretty-printed canonical `agent.toml` generated by Rust (`FlmConfig::to_toml`).
    pub toml_text: String,
    /// Pretty-printed canonical `mcp.json` generated by Rust (`McpConfig::export_mcp_json`).
    pub mcp_json_text: String,
    /// Path where user config changes are persisted (e.g. `~/.config/ferrislm/agent.toml`).
    pub persisted_path: String,
    /// Self-description of backing store for provenance, diagnostics, and UI display.
    pub store: ConfigStoreDescription,
    /// Per-key provenance breakdown from `ProvenanceTracker`.
    pub provenance: Vec<ConfigProvenanceItem>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_tts_response_mode_default_is_when_input_was_stt() {
        let cfg = VoiceConfig::default();
        assert_eq!(cfg.tts_response_mode, TtsResponseMode::WhenInputWasStt);
        assert!(!cfg.tts_response_mode.should_auto_speak(false));
        assert!(cfg.tts_response_mode.should_auto_speak(true));

        assert!(TtsResponseMode::AlwaysEnabled.should_auto_speak(false));
        assert!(TtsResponseMode::AlwaysEnabled.should_auto_speak(true));

        assert!(!TtsResponseMode::AlwaysDisabled.should_auto_speak(false));
        assert!(!TtsResponseMode::AlwaysDisabled.should_auto_speak(true));
    }
}
