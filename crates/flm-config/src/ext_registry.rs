//! Declared `[ext]` keys. Declaring a key here is what makes it typed end-to-end: the FFI
//! mirrors this list into a Dart enum and `flm config ext list` prints it.
//!
//! Undeclared keys are still accepted by [`crate::ext::ExtTable`] (that is the purpose of the
//! table) but only through the raw string API, and provenance marks them `ext:undeclared`.

pub use agent_vcs_core::{GitSshTransportMode, GitSshTransportModeDescriptor};

use crate::ext::{ExtKey, ExtValue, ExtValueKind};

/// Active theme mode of the frontends (`AppThemeMode` wire name: `system|light|dark|lights_out`).
pub const UI_THEME_MODE: ExtKey<String> = ExtKey::new("ui.theme_mode");
/// Whether the first-run onboarding wizard has been completed.
pub const UI_ONBOARDING_COMPLETED: ExtKey<bool> = ExtKey::new("ui.onboarding_completed");
/// Last opened Settings category (`SettingsCategory` name), restored on next open.
pub const UI_SETTINGS_LAST_CATEGORY: ExtKey<String> = ExtKey::new("ui.settings.last_category");
/// Desktop left rail width in logical pixels.
pub const UI_WORKBENCH_LEFT_RAIL_WIDTH: ExtKey<i64> = ExtKey::new("ui.workbench.left_rail_width");
/// Whether the user granted microphone / voice dictation access during onboarding.
pub const UI_MICROPHONE_PERMISSION_GRANTED: ExtKey<bool> =
    ExtKey::new("ui.microphone_permission_granted");
/// Whether the user granted the background inference service / wake-lock permission.
pub const UI_BACKGROUND_SERVICE_PERMISSION_GRANTED: ExtKey<bool> =
    ExtKey::new("ui.background_service_permission_granted");
/// Identifier of the system prompt preset new conversations start with.
pub const ASSISTANT_ACTIVE_PRESET: ExtKey<String> = ExtKey::new("assistant.active_preset");
/// Canonical Git/Jujutsu SSH & HTTPS transport mode (`auto_platform_default|in_process_pure_rust_ssh|system_ssh_broker|https_smart_git_fallback`).
pub const VCS_SSH_TRANSPORT_MODE: ExtKey<String> = ExtKey::new("vcs.ssh_transport_mode");
/// Orthogonal ephemeral session privacy toggle (`"true"` / `"false"`).
///
/// Suppresses all on-disk session persistence while keeping the active `SessionExecutionMode`
/// (`PlanReadOnly`, `Standard`, `Yolo`, `Anonymous`) intact.
pub const SESSION_EPHEMERAL: ExtKey<String> = ExtKey::new("session.ephemeral");

/// Canonical wire value enabling [`SESSION_EPHEMERAL`].
pub const SESSION_EPHEMERAL_TRUE: &str = "true";
/// Canonical wire value disabling [`SESSION_EPHEMERAL`].
pub const SESSION_EPHEMERAL_FALSE: &str = "false";
/// Closed set of canonical string values allowed for [`SESSION_EPHEMERAL`].
pub const VALID_SESSION_EPHEMERAL_VALUES: &[&str] =
    &[SESSION_EPHEMERAL_TRUE, SESSION_EPHEMERAL_FALSE];

/// Returns `true` when `[ext]."session.ephemeral"` is set to `"true"` (or boolean `true`).
#[must_use]
pub fn is_session_ephemeral_enabled(table: &crate::ext::ExtTable) -> bool {
    let Ok(key) = SESSION_EPHEMERAL.key_name() else {
        return false;
    };
    match table.get_raw(&key) {
        Some(toml::Value::Boolean(flag)) => *flag,
        Some(toml::Value::String(raw)) => raw.trim().eq_ignore_ascii_case(SESSION_EPHEMERAL_TRUE),
        _ => false,
    }
}

/// Closed set of canonical wire values allowed for [`VCS_SSH_TRANSPORT_MODE`].
pub const VALID_VCS_SSH_TRANSPORT_MODES: &[&str] = GitSshTransportMode::ALL_WIRE_NAMES;

impl ExtValue for GitSshTransportMode {
    const KIND: ExtValueKind = ExtValueKind::String;

    fn from_toml(value: &toml::Value) -> Option<Self> {
        let raw = value.as_str()?;
        match raw.parse::<Self>() {
            Ok(mode) => Some(mode),
            Err(err) => {
                tracing::warn!(error = %err, "Invalid GitSshTransportMode TOML value");
                None
            }
        }
    }

    fn into_toml(self) -> toml::Value {
        toml::Value::String(self.as_str().to_owned())
    }
}

/// Metadata for one declared key, for listings and FFI mirroring.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DeclaredExtKey {
    /// Dotted key name.
    pub name: &'static str,
    /// Value shape.
    pub kind: ExtValueKind,
    /// One-line human description.
    pub description: &'static str,
}

/// Every declared key. Keep in sync with the constants above (`tests::registry_is_complete`).
pub const DECLARED_EXT_KEYS: &[DeclaredExtKey] = &[
    DeclaredExtKey {
        name: UI_THEME_MODE.name(),
        kind: ExtValueKind::String,
        description: "Active theme mode of the frontends",
    },
    DeclaredExtKey {
        name: UI_ONBOARDING_COMPLETED.name(),
        kind: ExtValueKind::Bool,
        description: "First-run onboarding wizard completed",
    },
    DeclaredExtKey {
        name: UI_SETTINGS_LAST_CATEGORY.name(),
        kind: ExtValueKind::String,
        description: "Last opened Settings category",
    },
    DeclaredExtKey {
        name: UI_WORKBENCH_LEFT_RAIL_WIDTH.name(),
        kind: ExtValueKind::Integer,
        description: "Desktop left rail width (logical px)",
    },
    DeclaredExtKey {
        name: UI_MICROPHONE_PERMISSION_GRANTED.name(),
        kind: ExtValueKind::Bool,
        description: "Microphone / voice dictation permission granted",
    },
    DeclaredExtKey {
        name: UI_BACKGROUND_SERVICE_PERMISSION_GRANTED.name(),
        kind: ExtValueKind::Bool,
        description: "Background inference service permission granted",
    },
    DeclaredExtKey {
        name: ASSISTANT_ACTIVE_PRESET.name(),
        kind: ExtValueKind::String,
        description: "System prompt preset for new conversations",
    },
    DeclaredExtKey {
        name: VCS_SSH_TRANSPORT_MODE.name(),
        kind: ExtValueKind::String,
        description: "Canonical Git/Jujutsu SSH and Smart-HTTPS transport mode",
    },
    DeclaredExtKey {
        name: SESSION_EPHEMERAL.name(),
        kind: ExtValueKind::String,
        description: "Orthogonal ephemeral session privacy toggle (true|false)",
    },
];

/// Looks up a declared key by name.
#[must_use]
pub fn declared_ext_key(name: &str) -> Option<&'static DeclaredExtKey> {
    DECLARED_EXT_KEYS.iter().find(|key| key.name == name)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ext::{ExtKeyName, ExtTable, ExtValue};

    #[test]
    fn registry_keys_are_valid() {
        for key in DECLARED_EXT_KEYS {
            ExtKeyName::parse(key.name).unwrap_or_else(|err| panic!("{}: {err}", key.name));
        }
    }

    #[test]
    fn registry_is_complete_and_kinds_match() {
        assert_eq!(
            declared_ext_key(UI_THEME_MODE.name()).map(|k| k.kind),
            Some(<String as ExtValue>::KIND)
        );
        assert_eq!(
            declared_ext_key(UI_ONBOARDING_COMPLETED.name()).map(|k| k.kind),
            Some(<bool as ExtValue>::KIND)
        );
        assert_eq!(
            declared_ext_key(UI_SETTINGS_LAST_CATEGORY.name()).map(|k| k.kind),
            Some(<String as ExtValue>::KIND)
        );
        assert_eq!(
            declared_ext_key(UI_WORKBENCH_LEFT_RAIL_WIDTH.name()).map(|k| k.kind),
            Some(<i64 as ExtValue>::KIND)
        );
        assert_eq!(
            declared_ext_key(UI_MICROPHONE_PERMISSION_GRANTED.name()).map(|k| k.kind),
            Some(<bool as ExtValue>::KIND)
        );
        assert_eq!(
            declared_ext_key(UI_BACKGROUND_SERVICE_PERMISSION_GRANTED.name()).map(|k| k.kind),
            Some(<bool as ExtValue>::KIND)
        );
        assert_eq!(
            declared_ext_key(ASSISTANT_ACTIVE_PRESET.name()).map(|k| k.kind),
            Some(<String as ExtValue>::KIND)
        );
        assert_eq!(
            declared_ext_key(VCS_SSH_TRANSPORT_MODE.name()).map(|k| k.kind),
            Some(<String as ExtValue>::KIND)
        );
        assert_eq!(
            declared_ext_key(SESSION_EPHEMERAL.name()).map(|k| k.kind),
            Some(<String as ExtValue>::KIND)
        );
        assert_eq!(DECLARED_EXT_KEYS.len(), 9);
        let mut names: Vec<&str> = DECLARED_EXT_KEYS.iter().map(|k| k.name).collect();
        names.dedup();
        assert_eq!(
            names.len(),
            DECLARED_EXT_KEYS.len(),
            "duplicate declaration"
        );
    }

    #[test]
    fn declared_keys_default_to_unset() {
        let table = ExtTable::default();
        assert_eq!(UI_THEME_MODE.get(&table).expect("get"), None);
        assert_eq!(UI_ONBOARDING_COMPLETED.get(&table).expect("get"), None);
        assert_eq!(VCS_SSH_TRANSPORT_MODE.get(&table).expect("get"), None);
    }
}
