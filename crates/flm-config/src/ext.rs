//! The `[ext]` table: namespaced key/value entries persisted in `agent.toml`.
//!
//! Any layer (frontends, CLI, the agent) may store entries here without touching the
//! first-class schema (`docs/design/persistence_and_resume.md` §2.1, Track L69.A).
//!
//! Rust owns validation: key syntax, value shape, size limits and the rule that no `ext`
//! key may shadow a first-class section. Typed access goes through [`ExtKey`], whose
//! declared instances live in [`crate::ext_registry`].

use std::{collections::BTreeMap, fmt, marker::PhantomData, str::FromStr};

use serde::{Deserialize, Serialize};

use crate::error::ConfigError;

/// Maximum number of entries an `[ext]` table may hold.
pub const MAX_EXT_KEYS: usize = 256;
/// Maximum serialized size of a single `[ext]` value in bytes.
pub const MAX_EXT_VALUE_BYTES: usize = 4096;
/// Minimum number of dot-separated segments in an `[ext]` key (a namespace is mandatory).
pub const MIN_EXT_KEY_SEGMENTS: usize = 2;
/// Separator between key segments.
pub const EXT_KEY_SEGMENT_SEPARATOR: char = '.';
/// Name of the table inside `agent.toml`.
pub const EXT_TABLE_NAME: &str = "ext";

/// Top-level `agent.toml` sections that an `[ext]` key may never start with.
///
/// Kept in lock-step with [`crate::schema::FlmConfig`] by `tests::first_class_sections_match_schema`.
pub const FIRST_CLASS_SECTIONS: &[&str] = &[
    "schema_version",
    "execution",
    "backends",
    "routing",
    "scheduling",
    "filesystem",
    "shell",
    "network",
    "sandbox",
    "storage",
    "server",
    "voice",
    "mcp",
    "tools",
    "policy",
    "hooks",
    "session",
    "agent",
    "sampling",
    "memory",
    "hub",
    "keybindings",
    "notifications",
    "model_tiers",
    EXT_TABLE_NAME,
];

const FIRST_CLASS_AGENT_TUNABLE_KEYS: &[&str] = &[
    "tool_timeout_secs",
    "tool_timeout",
    "max_turn_steps",
    "checkpoint_stride",
    "session_state_debounce_ms",
    "async_upgrade_threshold_ms",
    "max_post_cancel_steps",
];

const ALLOWED_SESSION_EXT_SUBKEYS: &[&str] = &["ephemeral"];

/// A validated `[ext]` key such as `ui.theme_mode`.
///
/// Grammar: `^[a-z][a-z0-9_]*(\.[a-z][a-z0-9_]*)+$` — lowercase snake segments, at least
/// [`MIN_EXT_KEY_SEGMENTS`] of them, first segment not in [`FIRST_CLASS_SECTIONS`].
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(try_from = "String", into = "String")]
pub struct ExtKeyName(String);

impl ExtKeyName {
    /// Validates `raw` against the key grammar and the first-class-section rule.
    ///
    /// # Errors
    /// Returns [`ConfigError::ExtInvalidKey`] for a syntax violation and
    /// [`ConfigError::ExtShadowsSection`] when the namespace is a first-class section.
    pub fn parse(raw: &str) -> Result<Self, ConfigError> {
        let invalid = |reason: &str| ConfigError::ExtInvalidKey {
            key: raw.to_owned(),
            reason: reason.to_owned(),
        };
        let segments: Vec<&str> = raw.split(EXT_KEY_SEGMENT_SEPARATOR).collect();
        if segments.len() < MIN_EXT_KEY_SEGMENTS {
            return Err(invalid("a namespace is required, e.g. `ui.theme_mode`"));
        }
        let Some(&namespace) = segments.first() else {
            return Err(invalid("a namespace is required, e.g. `ui.theme_mode`"));
        };
        for segment in &segments {
            let mut chars = segment.chars();
            let Some(first) = chars.next() else {
                return Err(invalid("empty segment"));
            };
            if !first.is_ascii_lowercase() {
                return Err(invalid(
                    "each segment must start with a lowercase ASCII letter",
                ));
            }
            if !chars.all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '_') {
                return Err(invalid(
                    "segments may only contain lowercase ASCII letters, digits and `_`",
                ));
            }
        }
        let shadows_first_class = if namespace == "agent" {
            segments
                .get(1)
                .is_some_and(|sub| FIRST_CLASS_AGENT_TUNABLE_KEYS.contains(sub))
        } else if namespace == "session" {
            !(segments.len() == 2
                && segments
                    .get(1)
                    .is_some_and(|sub| ALLOWED_SESSION_EXT_SUBKEYS.contains(sub)))
        } else {
            FIRST_CLASS_SECTIONS.contains(&namespace)
        };
        if shadows_first_class {
            return Err(ConfigError::ExtShadowsSection {
                key: raw.to_owned(),
                section: namespace.to_owned(),
            });
        }
        Ok(Self(raw.to_owned()))
    }

    /// The namespace (first segment) of the key.
    #[must_use]
    pub fn namespace(&self) -> &str {
        self.0
            .split(EXT_KEY_SEGMENT_SEPARATOR)
            .next()
            .unwrap_or(self.0.as_str())
    }

    /// The full dotted key.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for ExtKeyName {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl FromStr for ExtKeyName {
    type Err = ConfigError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::parse(s)
    }
}

impl TryFrom<String> for ExtKeyName {
    type Error = ConfigError;

    fn try_from(value: String) -> Result<Self, Self::Error> {
        Self::parse(&value)
    }
}

impl From<ExtKeyName> for String {
    fn from(value: ExtKeyName) -> Self {
        value.0
    }
}

/// Shape of an `[ext]` value. Tables and nested arrays are deliberately excluded so every
/// value stays a single settings row in UIs and a single CLI argument.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExtValueKind {
    /// UTF-8 string.
    String,
    /// Boolean.
    Bool,
    /// 64-bit signed integer.
    Integer,
    /// 64-bit float.
    Float,
    /// Homogeneous list of strings.
    StringList,
}

impl ExtValueKind {
    /// Classifies a TOML value, or `None` when it is not an allowed `[ext]` shape.
    #[must_use]
    pub fn of(value: &toml::Value) -> Option<Self> {
        match value {
            toml::Value::String(_) => Some(Self::String),
            toml::Value::Boolean(_) => Some(Self::Bool),
            toml::Value::Integer(_) => Some(Self::Integer),
            toml::Value::Float(_) => Some(Self::Float),
            toml::Value::Array(items) if items.iter().all(toml::Value::is_str) => {
                Some(Self::StringList)
            }
            toml::Value::Array(_) | toml::Value::Datetime(_) | toml::Value::Table(_) => None,
        }
    }

    /// Stable lowercase name used in diagnostics and `flm config ext list`.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::String => "string",
            Self::Bool => "bool",
            Self::Integer => "integer",
            Self::Float => "float",
            Self::StringList => "string_list",
        }
    }
}

impl fmt::Display for ExtValueKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Rust types that can be stored in the `[ext]` table.
pub trait ExtValue: Sized {
    /// The TOML shape this type is stored as.
    const KIND: ExtValueKind;

    /// Converts from a TOML value of [`Self::KIND`]; `None` on shape mismatch.
    fn from_toml(value: &toml::Value) -> Option<Self>;

    /// Converts into the TOML representation.
    fn into_toml(self) -> toml::Value;
}

impl ExtValue for String {
    const KIND: ExtValueKind = ExtValueKind::String;

    fn from_toml(value: &toml::Value) -> Option<Self> {
        value.as_str().map(str::to_owned)
    }

    fn into_toml(self) -> toml::Value {
        toml::Value::String(self)
    }
}

impl ExtValue for bool {
    const KIND: ExtValueKind = ExtValueKind::Bool;

    fn from_toml(value: &toml::Value) -> Option<Self> {
        value.as_bool()
    }

    fn into_toml(self) -> toml::Value {
        toml::Value::Boolean(self)
    }
}

impl ExtValue for i64 {
    const KIND: ExtValueKind = ExtValueKind::Integer;

    fn from_toml(value: &toml::Value) -> Option<Self> {
        value.as_integer()
    }

    fn into_toml(self) -> toml::Value {
        toml::Value::Integer(self)
    }
}

impl ExtValue for f64 {
    const KIND: ExtValueKind = ExtValueKind::Float;

    fn from_toml(value: &toml::Value) -> Option<Self> {
        value.as_float()
    }

    fn into_toml(self) -> toml::Value {
        toml::Value::Float(self)
    }
}

impl ExtValue for Vec<String> {
    const KIND: ExtValueKind = ExtValueKind::StringList;

    fn from_toml(value: &toml::Value) -> Option<Self> {
        value
            .as_array()?
            .iter()
            .map(|item| item.as_str().map(str::to_owned))
            .collect()
    }

    fn into_toml(self) -> toml::Value {
        toml::Value::Array(self.into_iter().map(toml::Value::String).collect())
    }
}

/// A typed handle to one `[ext]` key, declared once in [`crate::ext_registry`].
///
/// `const`-constructible so the registry is a plain list of constants that the FFI can
/// mirror into a Dart enum.
#[derive(Debug)]
pub struct ExtKey<T: ExtValue> {
    name: &'static str,
    _marker: PhantomData<fn() -> T>,
}

impl<T: ExtValue> Clone for ExtKey<T> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<T: ExtValue> Copy for ExtKey<T> {}

impl<T: ExtValue> ExtKey<T> {
    /// Declares a key. The name is validated by `tests::registry_keys_are_valid` rather than
    /// at construction so this stays `const`.
    #[must_use]
    pub const fn new(name: &'static str) -> Self {
        Self {
            name,
            _marker: PhantomData,
        }
    }

    /// Raw dotted name.
    #[must_use]
    pub const fn name(&self) -> &'static str {
        self.name
    }

    /// Validated key name.
    ///
    /// # Errors
    /// Propagates [`ExtKeyName::parse`] errors for a malformed declaration.
    pub fn key_name(&self) -> Result<ExtKeyName, ConfigError> {
        ExtKeyName::parse(self.name)
    }

    /// Reads the typed value, `Ok(None)` when unset.
    ///
    /// # Errors
    /// Returns [`ConfigError::ExtTypeMismatch`] when the stored value has another shape.
    pub fn get(&self, table: &ExtTable) -> Result<Option<T>, ConfigError> {
        let key = self.key_name()?;
        let Some(raw) = table.entries.get(&key) else {
            return Ok(None);
        };
        T::from_toml(raw)
            .map(Some)
            .ok_or_else(|| ConfigError::ExtTypeMismatch {
                key: key.to_string(),
                expected: T::KIND.as_str().to_owned(),
                actual: ExtValueKind::of(raw)
                    .map_or_else(|| "unsupported".to_owned(), |kind| kind.as_str().to_owned()),
            })
    }

    /// Writes the typed value.
    ///
    /// # Errors
    /// Propagates [`ExtTable::insert`] errors (limits).
    pub fn set(&self, table: &mut ExtTable, value: T) -> Result<(), ConfigError> {
        table.insert(self.key_name()?, value.into_toml())
    }
}

/// The `[ext]` table itself: an ordered map of validated keys to scalar-shaped TOML values.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(transparent)]
pub struct ExtTable {
    entries: BTreeMap<ExtKeyName, toml::Value>,
}

impl Eq for ExtTable {}

impl ExtTable {
    /// True when no entries are stored (used to omit an empty `[ext]` header on save).
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Number of entries.
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Raw lookup.
    #[must_use]
    pub fn get_raw(&self, key: &ExtKeyName) -> Option<&toml::Value> {
        self.entries.get(key)
    }

    /// Iterates entries in key order.
    pub fn iter(&self) -> impl Iterator<Item = (&ExtKeyName, &toml::Value)> {
        self.entries.iter()
    }

    /// Inserts or replaces an entry after validating value shape and limits.
    ///
    /// # Errors
    /// [`ConfigError::ExtInvalidValue`] for an unsupported shape or oversize value,
    /// [`ConfigError::ExtLimitExceeded`] when the table is full.
    pub fn insert(&mut self, key: ExtKeyName, value: toml::Value) -> Result<(), ConfigError> {
        Self::validate_value(&key, &value)?;
        if !self.entries.contains_key(&key) && self.entries.len() >= MAX_EXT_KEYS {
            return Err(ConfigError::ExtLimitExceeded {
                limit: MAX_EXT_KEYS,
                actual: self.entries.len() + 1,
            });
        }
        self.entries.insert(key, value);
        Ok(())
    }

    /// Removes an entry, returning whether it existed.
    pub fn remove(&mut self, key: &ExtKeyName) -> bool {
        self.entries.remove(key).is_some()
    }

    /// Validates every entry (shape, size, count). Keys are validated on deserialization.
    ///
    /// # Errors
    /// Same errors as [`ExtTable::insert`].
    pub fn validate(&self) -> Result<(), ConfigError> {
        if self.entries.len() > MAX_EXT_KEYS {
            return Err(ConfigError::ExtLimitExceeded {
                limit: MAX_EXT_KEYS,
                actual: self.entries.len(),
            });
        }
        for (key, value) in &self.entries {
            Self::validate_value(key, value)?;
        }
        Ok(())
    }

    fn validate_value(key: &ExtKeyName, value: &toml::Value) -> Result<(), ConfigError> {
        if ExtValueKind::of(value).is_none() {
            return Err(ConfigError::ExtInvalidValue {
                key: key.to_string(),
                reason: "only strings, booleans, integers, floats and string lists are allowed"
                    .to_owned(),
            });
        }
        if key.as_str() == crate::ext_registry::VCS_SSH_TRANSPORT_MODE.name() {
            let Some(mode_str) = value.as_str() else {
                return Err(ConfigError::ExtInvalidValue {
                    key: key.to_string(),
                    reason: format!(
                        "expected string in {:?}",
                        crate::ext_registry::VALID_VCS_SSH_TRANSPORT_MODES
                    ),
                });
            };
            if !crate::ext_registry::VALID_VCS_SSH_TRANSPORT_MODES.contains(&mode_str) {
                return Err(ConfigError::ExtInvalidValue {
                    key: key.to_string(),
                    reason: format!(
                        "invalid transport mode '{mode_str}'; must be one of {:?}",
                        crate::ext_registry::VALID_VCS_SSH_TRANSPORT_MODES
                    ),
                });
            }
        }
        if key.as_str() == crate::ext_registry::SESSION_EPHEMERAL.name() {
            let valid = match value {
                toml::Value::Boolean(_) => true,
                toml::Value::String(raw) => {
                    crate::ext_registry::VALID_SESSION_EPHEMERAL_VALUES.contains(&raw.trim())
                }
                _ => false,
            };
            if !valid {
                return Err(ConfigError::ExtInvalidValue {
                    key: key.to_string(),
                    reason: format!(
                        "invalid session.ephemeral value; expected boolean or one of {:?}",
                        crate::ext_registry::VALID_SESSION_EPHEMERAL_VALUES
                    ),
                });
            }
        }
        let size = value.to_string().len();
        if size > MAX_EXT_VALUE_BYTES {
            return Err(ConfigError::ExtInvalidValue {
                key: key.to_string(),
                reason: format!("value is {size} bytes, limit is {MAX_EXT_VALUE_BYTES}"),
            });
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::schema::FlmConfig;

    #[test]
    fn first_class_sections_match_schema() {
        let toml_text = FlmConfig::default().to_toml().expect("to_toml");
        let table: toml::Table = toml::from_str(&toml_text).expect("parse");
        let mut from_schema: Vec<&str> = table.keys().map(String::as_str).collect();
        // Sections omitted when empty still count as first-class.
        for section in [
            "hooks",
            "memory",
            "keybindings",
            "notifications",
            "model_tiers",
            EXT_TABLE_NAME,
        ] {
            if !from_schema.contains(&section) {
                from_schema.push(section);
            }
        }
        from_schema.sort_unstable();
        let mut declared: Vec<&str> = FIRST_CLASS_SECTIONS.to_vec();
        declared.sort_unstable();
        assert_eq!(
            declared, from_schema,
            "FIRST_CLASS_SECTIONS drifted from FlmConfig"
        );
    }

    #[test]
    fn key_grammar() {
        ExtKeyName::parse("ui.theme_mode").expect("two-segment key");
        ExtKeyName::parse("agent.notes.style_v2").expect("three-segment key");
        for bad in [
            "theme",
            "Ui.theme",
            "ui.Theme",
            "ui..x",
            ".ui",
            "ui.",
            "ui.thème",
            "ui.a-b",
        ] {
            assert!(
                matches!(
                    ExtKeyName::parse(bad),
                    Err(ConfigError::ExtInvalidKey { .. })
                ),
                "{bad} should be rejected"
            );
        }
        assert!(matches!(
            ExtKeyName::parse("execution.default_mode"),
            Err(ConfigError::ExtShadowsSection { .. })
        ));
    }

    #[test]
    fn value_shapes_and_limits() {
        let mut table = ExtTable::default();
        let key = ExtKeyName::parse("ui.x").expect("key");
        assert!(matches!(
            table.insert(key.clone(), toml::Value::Table(toml::Table::new())),
            Err(ConfigError::ExtInvalidValue { .. })
        ));
        assert!(matches!(
            table.insert(
                key.clone(),
                toml::Value::Array(vec![
                    toml::Value::Integer(1),
                    toml::Value::String("a".into())
                ])
            ),
            Err(ConfigError::ExtInvalidValue { .. })
        ));
        assert!(matches!(
            table.insert(
                key.clone(),
                toml::Value::String("x".repeat(MAX_EXT_VALUE_BYTES + 1))
            ),
            Err(ConfigError::ExtInvalidValue { .. })
        ));
        table
            .insert(key, toml::Value::Boolean(true))
            .expect("boolean value is accepted");
        for i in 0..MAX_EXT_KEYS {
            let k = ExtKeyName::parse(&format!("bulk.k{i}")).expect("key");
            let outcome = table.insert(k, toml::Value::Integer(0));
            if i + 1 < MAX_EXT_KEYS {
                outcome.expect("table below MAX_EXT_KEYS accepts insert");
            } else {
                assert!(matches!(outcome, Err(ConfigError::ExtLimitExceeded { .. })));
            }
        }
    }

    #[test]
    fn typed_key_round_trip_and_mismatch() {
        const RAIL: ExtKey<i64> = ExtKey::new("ui.rail_width");
        const RAIL_AS_STRING: ExtKey<String> = ExtKey::new("ui.rail_width");
        let mut table = ExtTable::default();
        assert_eq!(RAIL.get(&table).expect("get"), None);
        RAIL.set(&mut table, 280).expect("set");
        assert_eq!(RAIL.get(&table).expect("get"), Some(280));
        assert!(matches!(
            RAIL_AS_STRING.get(&table),
            Err(ConfigError::ExtTypeMismatch { .. })
        ));
    }

    #[test]
    fn toml_round_trip_through_flm_config() {
        let text = r#"
[ext]
"ui.theme_mode" = "lights_out"
"ui.onboarding_completed" = true
"agent.tags" = ["a", "b"]
"#;
        let cfg = FlmConfig::from_toml(text).expect("parse");
        assert_eq!(cfg.ext.len(), 3);
        let out = cfg.to_toml().expect("to_toml");
        let again = FlmConfig::from_toml(&out).expect("reparse");
        assert_eq!(again.ext, cfg.ext);
        assert!(FlmConfig::from_toml("[ext]\n\"execution.x\" = 1\n").is_err());
        assert!(FlmConfig::from_toml("[ext]\n\"ui.x\" = { a = 1 }\n").is_err());
    }

    #[test]
    fn vcs_ssh_transport_mode_canonical_validation() {
        use crate::ext_registry::{VALID_VCS_SSH_TRANSPORT_MODES, VCS_SSH_TRANSPORT_MODE};
        let mut table = ExtTable::default();
        for &valid_mode in VALID_VCS_SSH_TRANSPORT_MODES {
            VCS_SSH_TRANSPORT_MODE
                .set(&mut table, valid_mode.to_owned())
                .expect("canonical transport mode must be accepted");
            assert_eq!(
                VCS_SSH_TRANSPORT_MODE.get(&table).expect("get").as_deref(),
                Some(valid_mode)
            );
        }
        for invalid_synonym in ["rust", "in_process", "system", "https", "web", "bogus", ""] {
            assert!(
                matches!(
                    VCS_SSH_TRANSPORT_MODE.set(&mut table, invalid_synonym.to_owned()),
                    Err(ConfigError::ExtInvalidValue { .. })
                ),
                "synonym or invalid mode '{invalid_synonym}' must fail loudly"
            );
        }
    }
}
