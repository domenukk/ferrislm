#![forbid(unsafe_code)]
//! Secret references by pointer (`keychain:...` or `env:...`).
//!
//! Enforces that raw API keys and passwords are never persisted as literal strings
//! in configuration files (`agent.toml`).

use std::{
    fmt,
    path::{Path, PathBuf},
    str::FromStr,
};

use serde::{Deserialize, Deserializer, Serialize, Serializer, de};

use crate::error::{ConfigError, REDACTED_SECRET_LITERAL};

const DOTENV_FILENAME: &str = ".env";
const LOCAL_SECRET_TOML_FILES: [&str; 4] = [
    "agent.local.toml",
    "secrets.toml",
    ".ferrislm/agent.local.toml",
    ".ferrislm/secrets.toml",
];
const WORKSPACE_ROOT_MARKERS: [&str; 3] = [".git", ".ferrislm", ".flm"];
const SHARED_SYSTEM_DIRS: [&str; 7] = [
    "/tmp",
    "/var/tmp",
    "/private/tmp",
    "/var",
    "/private",
    "/home",
    "/Users",
];

/// Strongly typed secret pointer referencing an external secure store or environment variable.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum SecretRef {
    /// Reference to a key stored in the OS platform keychain / keystore.
    Keychain(String),
    /// Reference to an environment variable name.
    Env(String),
}

impl SecretRef {
    /// Creates a keychain reference.
    #[must_use]
    pub fn keychain(key: impl Into<String>) -> Self {
        Self::Keychain(key.into())
    }

    /// Creates an environment variable reference.
    #[must_use]
    pub fn env(var_name: impl Into<String>) -> Self {
        Self::Env(var_name.into())
    }

    /// Returns the target reference identifier or variable name.
    #[must_use]
    pub fn target_name(&self) -> &str {
        match self {
            Self::Keychain(k) => k,
            Self::Env(e) => e,
        }
    }

    /// Returns the scheme prefix (`keychain` or `env`).
    #[must_use]
    pub const fn scheme(&self) -> &'static str {
        match self {
            Self::Keychain(_) => "keychain",
            Self::Env(_) => "env",
        }
    }

    /// Resolves the referenced secret from the host environment, `.env`, `agent.local.toml`/`secrets.toml`, or keychain.
    ///
    /// # Errors
    /// Returns [`ConfigError`] if the reference is unresolvable or invalid.
    pub fn resolve(&self) -> Result<Option<String>, ConfigError> {
        match self {
            Self::Env(var_name) => {
                let clean = var_name.trim();
                if !crate::model_tiers::is_valid_env_var_name(clean) {
                    return Err(ConfigError::MalformedSecretRef {
                        value: format!("env:{REDACTED_SECRET_LITERAL}"),
                        reason: "env variable name must consist of ASCII [A-Z0-9_]+".to_owned(),
                    });
                }
                match std::env::var(clean) {
                    Ok(val) if !val.trim().is_empty() => Ok(Some(val)),
                    Ok(_) | Err(std::env::VarError::NotPresent) => {
                        Ok(resolve_secret_from_local_files(clean))
                    }
                    Err(std::env::VarError::NotUnicode(_)) => Err(ConfigError::InvalidValue {
                        key: format!("env:{clean}"),
                        value: "<non-unicode>".to_owned(),
                        expected: "valid UTF-8 string in environment variable".to_owned(),
                    }),
                }
            }
            Self::Keychain(key) => {
                let env_key = format!(
                    "FLM_KEYCHAIN_{}",
                    key.to_ascii_uppercase().replace('-', "_")
                );
                if let Some(val) = resolve_secret_from_env_or_local_files(&env_key) {
                    return Ok(Some(val));
                }
                Ok(resolve_secret_from_local_files(key))
            }
        }
    }
}

/// Resolves a secret variable from process environment, gitignored `.env` files, or gitignored `agent.local.toml` / `secrets.toml`.
#[must_use]
pub fn resolve_secret_from_env_or_local_files(var_name: &str) -> Option<String> {
    match std::env::var(var_name) {
        Ok(val) => {
            let trimmed = val.trim();
            if !trimmed.is_empty() {
                return Some(trimmed.to_owned());
            }
        }
        Err(_unset) => {}
    }
    resolve_secret_from_local_files(var_name)
}

fn is_forbidden_secret_dir(dir: &Path, sys_temp: &Path) -> bool {
    dir.parent().is_none()
        || dir == sys_temp
        || SHARED_SYSTEM_DIRS.iter().any(|p| dir == Path::new(p))
}

fn has_workspace_root_marker(dir: &Path) -> bool {
    WORKSPACE_ROOT_MARKERS
        .iter()
        .any(|marker| dir.join(marker).exists())
}

fn detect_user_home_dir() -> Option<PathBuf> {
    std::env::var_os("HOME")
        .or_else(|| std::env::var_os("USERPROFILE"))
        .map(PathBuf::from)
        .filter(|p| !p.as_os_str().is_empty())
}

fn push_unique_dir(out: &mut Vec<PathBuf>, candidate: PathBuf) {
    if !out.iter().any(|existing| existing == &candidate) {
        out.push(candidate);
    }
}

/// Collects candidate directories starting at `start`, stopping at the nearest workspace/git root
/// (`.git`, `.ferrislm`, or `.flm`) and never crossing the user home directory, system temp roots, or `/`.
/// When no workspace root marker is present, only `start` itself is considered.
fn collect_bounded_workspace_dirs(
    start: &Path,
    sys_temp: &Path,
    home_dir: Option<&Path>,
    out: &mut Vec<PathBuf>,
) {
    let mut chain = Vec::new();
    let mut marker_found = false;
    let mut cur = Some(start);
    while let Some(dir) = cur {
        if is_forbidden_secret_dir(dir, sys_temp) {
            break;
        }
        if home_dir.is_some_and(|home| dir == home) {
            break;
        }
        chain.push(dir.to_path_buf());
        if has_workspace_root_marker(dir) {
            marker_found = true;
            break;
        }
        cur = dir.parent();
    }
    if !marker_found {
        chain.truncate(1);
    }
    for dir in chain {
        push_unique_dir(out, dir);
    }
}

pub(crate) fn resolve_secret_from_local_files_in(
    var_name: &str,
    start_dirs: &[&Path],
    config_dirs: &[PathBuf],
    sys_temp: &Path,
    home_dir: Option<&Path>,
) -> Option<String> {
    let mut candidate_dirs = Vec::new();
    for &start in start_dirs {
        collect_bounded_workspace_dirs(start, sys_temp, home_dir, &mut candidate_dirs);
    }
    for cfg_dir in config_dirs {
        if !is_forbidden_secret_dir(cfg_dir, sys_temp) {
            push_unique_dir(&mut candidate_dirs, cfg_dir.clone());
        }
    }

    for dir in &candidate_dirs {
        let dotenv_path = dir.join(DOTENV_FILENAME);
        match std::fs::read_to_string(&dotenv_path) {
            Ok(contents) => {
                if let Some(val) = parse_dotenv_key(&contents, var_name) {
                    return Some(val);
                }
            }
            Err(_unreadable) => {}
        }
        for rel in LOCAL_SECRET_TOML_FILES {
            let toml_path = dir.join(rel);
            match std::fs::read_to_string(&toml_path) {
                Ok(contents) => {
                    if let Some(val) = parse_toml_secret_key(&contents, var_name) {
                        return Some(val);
                    }
                }
                Err(_unreadable) => {}
            }
        }
    }
    None
}

fn resolve_secret_from_local_files(var_name: &str) -> Option<String> {
    let mut owned_starts = Vec::new();
    match std::env::current_dir() {
        Ok(cwd) => owned_starts.push(cwd),
        Err(err) => {
            tracing::trace!(error = %err, "current_dir unavailable during local secret lookup");
        }
    }
    match std::env::var("CARGO_MANIFEST_DIR") {
        Ok(manifest) => {
            let trimmed = manifest.trim();
            if !trimmed.is_empty() {
                owned_starts.push(PathBuf::from(trimmed));
            }
        }
        Err(_unset) => {}
    }
    let start_refs: Vec<&Path> = owned_starts.iter().map(PathBuf::as_path).collect();
    let config_dirs = crate::loader_memory::default_global_flm_config_dirs();
    let sys_temp = std::env::temp_dir();
    let home_dir = detect_user_home_dir();
    resolve_secret_from_local_files_in(
        var_name,
        &start_refs,
        &config_dirs,
        &sys_temp,
        home_dir.as_deref(),
    )
}

fn parse_dotenv_key(contents: &str, target_key: &str) -> Option<String> {
    for line in contents.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let stripped = trimmed.strip_prefix("export ").unwrap_or(trimmed).trim();
        if let Some((k, v)) = stripped.split_once('=')
            && k.trim() == target_key
        {
            let val = v.trim().trim_matches('"').trim_matches('\'').trim();
            if !val.is_empty() {
                return Some(val.to_owned());
            }
        }
    }
    None
}

fn parse_toml_secret_key(contents: &str, target_key: &str) -> Option<String> {
    let parsed: toml::Value = match toml::from_str(contents) {
        Ok(val) => val,
        Err(err) => {
            tracing::warn!(target_key, error = %err, "failed parsing secrets TOML file; skipping corrupt file");
            return None;
        }
    };
    if let Some(val) = parsed
        .get("secrets")
        .and_then(|s| s.get(target_key))
        .and_then(toml::Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        return Some(val.to_owned());
    }
    if let Some(val) = parsed
        .get(target_key)
        .and_then(toml::Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        return Some(val.to_owned());
    }
    None
}

impl fmt::Display for SecretRef {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Keychain(k) => write!(f, "keychain:{k}"),
            Self::Env(e) => write!(f, "env:{e}"),
        }
    }
}

impl FromStr for SecretRef {
    type Err = ConfigError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let trimmed = s.trim();
        if let Some(rest) = trimmed.strip_prefix("keychain:") {
            let key = rest.trim();
            if key.is_empty() {
                return Err(ConfigError::MalformedSecretRef {
                    value: "keychain:".to_owned(),
                    reason: "keychain key identifier cannot be empty".to_owned(),
                });
            }
            Ok(Self::Keychain(key.to_owned()))
        } else if let Some(rest) = trimmed.strip_prefix("env:") {
            let var_name = rest.trim();
            if var_name.is_empty() {
                return Err(ConfigError::MalformedSecretRef {
                    value: "env:".to_owned(),
                    reason: "env variable name cannot be empty".to_owned(),
                });
            }
            if !crate::model_tiers::is_valid_env_var_name(var_name) {
                return Err(ConfigError::MalformedSecretRef {
                    value: format!("env:{REDACTED_SECRET_LITERAL}"),
                    reason: "env variable name must consist of ASCII [A-Z0-9_]+".to_owned(),
                });
            }
            Ok(Self::Env(var_name.to_owned()))
        } else {
            // Redact raw secret literal so plaintext tokens never leak into errors or logs.
            Err(ConfigError::RawSecretLiteralForbidden {
                key: REDACTED_SECRET_LITERAL.to_owned(),
            })
        }
    }
}

impl Serialize for SecretRef {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        serializer.serialize_str(&self.to_string())
    }
}

impl<'de> Deserialize<'de> for SecretRef {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let s = String::deserialize(deserializer)?;
        Self::from_str(&s).map_err(de::Error::custom)
    }
}
