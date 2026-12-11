#![forbid(unsafe_code)]
//! Strongly-typed remote model secret references (`vault:...`, `env:...`, `keychain:...`) and
//! canonical keystore wire-key constructors (`[S-01]`, `Wave R3`).

use std::{fmt, str::FromStr};

use serde::{Deserialize, Deserializer, Serialize, Serializer, de};

use crate::{error::ConfigError, secrets::SecretRef};

/// Canonical URI scheme prefix for environment-variable secret references (`"env:"`).
pub const ENV_REF_PREFIX: &str = "env:";

/// Canonical URI scheme prefix for AES-256-GCM keystore vault secret references (`"vault:"`).
pub const VAULT_REF_PREFIX: &str = "vault:";

/// Canonical URI scheme prefix for OS keychain secret references (`"keychain:"`).
pub const KEYCHAIN_REF_PREFIX: &str = "keychain:";

/// Canonical keystore vault wire-key prefix for per-model remote catalogue API keys.
pub const REMOTE_MODEL_VAULT_WIRE_KEY_PREFIX: &str = "flm_remote_model_api_key:";

/// Canonical keystore vault wire-key prefix for per-provider preset API tokens.
pub const PROVIDER_PRESET_VAULT_WIRE_KEY_PREFIX: &str = "flm_secure_provider_token:";

/// Canonical filename for the AES-256-GCM encrypted keystore vault inside `store_dir`.
pub const KEYSTORE_VAULT_FILE_NAME: &str = "keystore_vault.enc";

/// Callback signature for resolving `vault:<wire_key>` or `env:<VAR>` secret references at runtime.
pub type SecretLookupFn = dyn Fn(&str) -> Option<String> + Send + Sync;

/// Constructs the canonical keystore vault `wire_key` for a remote catalogue model (`"flm_remote_model_api_key:<canonical_id>"`).
#[must_use]
pub fn remote_model_vault_wire_key(canonical_id: &str) -> String {
    format!(
        "{REMOTE_MODEL_VAULT_WIRE_KEY_PREFIX}{}",
        canonical_id.trim()
    )
}

/// Constructs the canonical keystore vault `wire_key` for a cloud provider preset (`"flm_secure_provider_token:<preset_slug>"`).
#[must_use]
pub fn provider_preset_vault_wire_key(preset_slug: &str) -> String {
    format!(
        "{PROVIDER_PRESET_VAULT_WIRE_KEY_PREFIX}{}",
        preset_slug.trim().to_ascii_lowercase()
    )
}

/// Validates that an environment variable identifier consists strictly of ASCII `[A-Z0-9_]+`.
#[must_use]
pub fn is_valid_env_var_name(name: &str) -> bool {
    let trimmed = name.trim();
    !trimmed.is_empty()
        && trimmed
            .bytes()
            .all(|b| b.is_ascii_uppercase() || b.is_ascii_digit() || b == b'_')
}

/// Strongly-typed secret pointer stored in `[[model_tiers.remote_models]].api_key_ref`.
///
/// Guarantees that literal plaintext API keys are rejected at serialization/parse boundaries while
/// supporting `vault:<wire_key>`, `env:<VAR>`, and `keychain:<KEY>` references.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum RemoteApiKeyRef {
    /// Reference to an `E0ENC` `AES-256-GCM` entry in `<store_dir>/keystore_vault.enc`.
    Vault(String),
    /// Reference to an environment variable (`[A-Z0-9_]+`).
    Env(String),
    /// Reference to an OS platform keychain entry.
    Keychain(String),
}

impl RemoteApiKeyRef {
    /// Creates a `vault:<wire_key>` reference.
    #[must_use]
    pub fn vault(wire_key: impl Into<String>) -> Self {
        Self::Vault(wire_key.into())
    }

    /// Creates a `vault:flm_remote_model_api_key:<canonical_id>` reference.
    #[must_use]
    pub fn remote_model_vault(canonical_id: &str) -> Self {
        Self::Vault(remote_model_vault_wire_key(canonical_id))
    }

    /// Creates an `env:<var_name>` reference.
    #[must_use]
    pub fn env(var_name: impl Into<String>) -> Self {
        Self::Env(var_name.into())
    }

    /// Creates a `keychain:<key>` reference.
    #[must_use]
    pub fn keychain(key: impl Into<String>) -> Self {
        Self::Keychain(key.into())
    }

    /// Returns the target wire key or variable name without the scheme prefix.
    #[must_use]
    pub fn target_name(&self) -> &str {
        match self {
            Self::Vault(k) | Self::Env(k) | Self::Keychain(k) => k,
        }
    }

    /// Returns the scheme prefix (`"vault"`, `"env"`, or `"keychain"`).
    #[must_use]
    pub const fn scheme(&self) -> &'static str {
        match self {
            Self::Vault(_) => "vault",
            Self::Env(_) => "env",
            Self::Keychain(_) => "keychain",
        }
    }

    /// Resolves this secret reference via an optional [`SecretLookupFn`] (`vault:` / `env:`),
    /// falling back to process environment and gitignored local secret files for `env:` / `keychain:`.
    #[must_use]
    pub fn resolve_with(&self, secret_resolver: Option<&SecretLookupFn>) -> Option<String> {
        let full_ref = self.to_string();
        if let Some(resolver) = secret_resolver
            && let Some(resolved) = resolver(&full_ref)
        {
            let trimmed = resolved.trim();
            if !trimmed.is_empty() {
                return Some(trimmed.to_owned());
            }
        }
        match self {
            Self::Vault(_) => None,
            Self::Env(var_name) => {
                let clean = var_name.trim();
                if !is_valid_env_var_name(clean) {
                    tracing::warn!(
                        "rejecting RemoteApiKeyRef::Env with invalid variable identifier"
                    );
                    return None;
                }
                crate::secrets::resolve_secret_from_env_or_local_files(clean)
            }
            Self::Keychain(key) => match SecretRef::Keychain(key.clone()).resolve() {
                Ok(Some(val)) if !val.trim().is_empty() => Some(val.trim().to_owned()),
                Ok(_) => None,
                Err(err) => {
                    tracing::debug!(error = %err, key = %key, "keychain secret_ref resolution failed");
                    None
                }
            },
        }
    }
}

impl From<SecretRef> for RemoteApiKeyRef {
    fn from(value: SecretRef) -> Self {
        match value {
            SecretRef::Keychain(k) => Self::Keychain(k),
            SecretRef::Env(v) => Self::Env(v),
        }
    }
}

impl PartialEq<str> for RemoteApiKeyRef {
    fn eq(&self, other: &str) -> bool {
        let trimmed = other.trim();
        match self {
            Self::Vault(k) => trimmed
                .strip_prefix(VAULT_REF_PREFIX)
                .is_some_and(|rest| rest == k),
            Self::Env(v) => trimmed
                .strip_prefix(ENV_REF_PREFIX)
                .is_some_and(|rest| rest == v),
            Self::Keychain(k) => trimmed
                .strip_prefix(KEYCHAIN_REF_PREFIX)
                .is_some_and(|rest| rest == k),
        }
    }
}

impl PartialEq<&str> for RemoteApiKeyRef {
    fn eq(&self, other: &&str) -> bool {
        self == *other
    }
}

impl PartialEq<String> for RemoteApiKeyRef {
    fn eq(&self, other: &String) -> bool {
        self == other.as_str()
    }
}

impl fmt::Display for RemoteApiKeyRef {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Vault(k) => write!(f, "{VAULT_REF_PREFIX}{k}"),
            Self::Env(v) => write!(f, "{ENV_REF_PREFIX}{v}"),
            Self::Keychain(k) => write!(f, "{KEYCHAIN_REF_PREFIX}{k}"),
        }
    }
}

impl FromStr for RemoteApiKeyRef {
    type Err = ConfigError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let trimmed = s.trim();
        if let Some(rest) = trimmed.strip_prefix(VAULT_REF_PREFIX) {
            let wire_key = rest.trim();
            if wire_key.is_empty() {
                return Err(ConfigError::MalformedSecretRef {
                    value: VAULT_REF_PREFIX.to_owned(),
                    reason: "vault wire_key identifier cannot be empty".to_owned(),
                });
            }
            Ok(Self::Vault(wire_key.to_owned()))
        } else if let Some(rest) = trimmed.strip_prefix(ENV_REF_PREFIX) {
            let var_name = rest.trim();
            if var_name.is_empty() {
                return Err(ConfigError::MalformedSecretRef {
                    value: ENV_REF_PREFIX.to_owned(),
                    reason: "env variable name cannot be empty".to_owned(),
                });
            }
            if !is_valid_env_var_name(var_name) {
                return Err(ConfigError::MalformedSecretRef {
                    value: format!("{ENV_REF_PREFIX}{}", crate::error::REDACTED_SECRET_LITERAL),
                    reason: "env variable name must consist of ASCII [A-Z0-9_]+".to_owned(),
                });
            }
            Ok(Self::Env(var_name.to_owned()))
        } else if let Some(rest) = trimmed.strip_prefix(KEYCHAIN_REF_PREFIX) {
            let key = rest.trim();
            if key.is_empty() {
                return Err(ConfigError::MalformedSecretRef {
                    value: KEYCHAIN_REF_PREFIX.to_owned(),
                    reason: "keychain key identifier cannot be empty".to_owned(),
                });
            }
            Ok(Self::Keychain(key.to_owned()))
        } else {
            Err(ConfigError::RawSecretLiteralForbidden {
                key: crate::error::REDACTED_SECRET_LITERAL.to_owned(),
            })
        }
    }
}

impl Serialize for RemoteApiKeyRef {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        serializer.serialize_str(&self.to_string())
    }
}

impl<'de> Deserialize<'de> for RemoteApiKeyRef {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let raw = String::deserialize(deserializer)?;
        Self::from_str(&raw).map_err(de::Error::custom)
    }
}
