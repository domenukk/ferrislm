#![forbid(unsafe_code)]
//! Provenance tracking for configuration values across the precedence chain.
//!
//! Allows the Settings UI and debugging diagnostics to display the exact layer
//! and source file/variable where every configuration key was resolved from.

use std::{collections::BTreeMap, fmt};

use serde::{Deserialize, Serialize};

/// Precedence layer in the configuration hierarchy.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize, Default,
)]
#[serde(rename_all = "snake_case")]
pub enum ConfigLayer {
    /// Built-in compile-time defaults.
    #[default]
    Default,
    /// System-wide global configuration (`/etc/flm/agent.toml`).
    System,
    /// User configuration (`$XDG_CONFIG_HOME/flm/agent.toml`).
    User,
    /// Workspace / project configuration (`./agent.toml`).
    Workspace,
    /// Environment variables (`FLM_*`).
    Environment,
    /// Command-line arguments and flags.
    CliFlag,
    /// Ephemeral per-conversation UI override (narrowing only).
    ConversationOverride,
}

impl ConfigLayer {
    /// Returns human-readable display name for this layer.
    #[must_use]
    pub const fn display_name(self) -> &'static str {
        match self {
            Self::Default => "Built-in Default",
            Self::System => "System Config",
            Self::User => "User Config",
            Self::Workspace => "Workspace Config",
            Self::Environment => "Environment (FLM_*)",
            Self::CliFlag => "CLI Flag",
            Self::ConversationOverride => "Conversation Override",
        }
    }

    /// Returns the static string representation of this layer.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Default => "default",
            Self::System => "system",
            Self::User => "user",
            Self::Workspace => "workspace",
            Self::Environment => "environment",
            Self::CliFlag => "cli_flag",
            Self::ConversationOverride => "conversation_override",
        }
    }
}

impl fmt::Display for ConfigLayer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.display_name())
    }
}

/// Recorded provenance metadata for a single configuration key.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SettingProvenance {
    /// Key path (e.g. "`execution.default_mode`").
    pub key: String,
    /// Layer that provided this value.
    pub layer: ConfigLayer,
    /// Optional file path, environment variable name, or description.
    pub source: Option<String>,
}

/// Collection mapping configuration keys to their resolved provenance.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct ProvenanceTracker {
    entries: BTreeMap<String, SettingProvenance>,
}

impl ProvenanceTracker {
    /// Creates a new empty provenance tracker.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            entries: BTreeMap::new(),
        }
    }

    /// Records provenance for a specific configuration key.
    pub fn record(&mut self, key: &str, layer: ConfigLayer, source: Option<&str>) {
        self.entries.insert(
            key.to_owned(),
            SettingProvenance {
                key: key.to_owned(),
                layer,
                source: source.map(str::to_owned),
            },
        );
    }

    /// Retrieves provenance for a specific configuration key.
    #[must_use]
    pub fn get(&self, key: &str) -> Option<&SettingProvenance> {
        self.entries.get(key)
    }

    /// Returns the layer responsible for a key, falling back to `Default`.
    #[must_use]
    pub fn layer_for(&self, key: &str) -> ConfigLayer {
        if let Some(entry) = self.entries.get(key) {
            return entry.layer;
        }
        let prefix = format!("{key}.");
        for (k, v) in &self.entries {
            if k.starts_with(&prefix) {
                return v.layer;
            }
        }
        ConfigLayer::Default
    }

    /// Returns an iterator over all recorded provenance entries.
    pub fn iter(&self) -> impl Iterator<Item = (&String, &SettingProvenance)> {
        self.entries.iter()
    }

    /// Returns all provenance entries as a map.
    #[must_use]
    pub const fn entries(&self) -> &BTreeMap<String, SettingProvenance> {
        &self.entries
    }
}
