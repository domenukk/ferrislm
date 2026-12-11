//! `[shell]`, `[privacy]`, and `[resources]` wire surface (`WireAppConfig`) extracted from `api::config`.

use flm_chat::ChatError;
pub use flm_config::FlmConfig;
use flm_config::{ConfigOverviewSnapshot, ExtKey, SessionExecutionMode};

/// Default shell engine wire identifier (`"sh"`).
const fn default_shell_engine_str() -> &'static str {
    "sh"
}

fn default_shell_engine() -> String {
    default_shell_engine_str().to_owned()
}

const fn default_redact_secrets() -> bool {
    true
}

/// Default maximum RSS budget in GiB (`8`).
pub const DEFAULT_MAX_RSS_GIB: u32 = 8;

/// Default VRAM headroom reserve in MiB (`512`).
pub const DEFAULT_VRAM_HEADROOM_MIB: u32 = 512;

/// Default Class S streaming chunk size in tokens/bytes (`4096`).
pub const DEFAULT_CLASS_S_CHUNK_SIZE: u32 = 4096;

const fn default_max_rss_gib() -> u32 {
    DEFAULT_MAX_RSS_GIB
}

const fn default_vram_headroom_mib() -> u32 {
    DEFAULT_VRAM_HEADROOM_MIB
}

const fn default_class_s_chunk_size() -> u32 {
    DEFAULT_CLASS_S_CHUNK_SIZE
}

const fn ext_key_privacy_anonymous_mode() -> &'static str {
    "privacy.anonymous_mode"
}

const fn ext_key_privacy_redact_secrets() -> &'static str {
    "privacy.redact_secrets_in_logs"
}

const fn ext_key_privacy_network_quarantine() -> &'static str {
    "privacy.network_quarantine_strict"
}

const fn ext_key_resources_max_rss_gib() -> &'static str {
    "resources.max_rss_gib"
}

const fn ext_key_resources_vram_headroom_mib() -> &'static str {
    "resources.vram_headroom_mib"
}

const fn ext_key_resources_class_s_chunk_size() -> &'static str {
    "resources.class_s_chunk_size"
}

/// `[shell]` surface exposed over `flm-ffi` (`L84.I.1`).
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct ShellConfig {
    /// Whether sandboxed `/system/bin/sh` execution is enabled on Android/mobile.
    #[serde(default)]
    pub enabled_on_mobile: bool,
    /// Whether unrestricted full desktop shell mode (`$SHELL` / `bash`) is enabled.
    #[serde(default)]
    pub full_shell: bool,
    /// Default execution engine identifier (e.g. `"sh"`, `"bash"`, `"zsh"`, `"python"`).
    #[serde(default = "default_shell_engine")]
    pub default_engine: String,
}

impl Default for ShellConfig {
    fn default() -> Self {
        Self {
            enabled_on_mobile: false,
            full_shell: false,
            default_engine: default_shell_engine(),
        }
    }
}

/// `[privacy]` surface exposed over `flm-ffi` (`L84.I.1`).
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct PrivacyConfig {
    /// Zero disk persistence (`SessionExecutionMode::Anonymous`) when enabled.
    #[serde(default)]
    pub anonymous_mode: bool,
    /// Automatically redact API keys, tokens, and secrets in logs and telemetry.
    #[serde(default = "default_redact_secrets")]
    pub redact_secrets_in_logs: bool,
    /// Strictly block unapproved outbound LAN/external network requests.
    #[serde(default)]
    pub network_quarantine_strict: bool,
}

impl Default for PrivacyConfig {
    fn default() -> Self {
        Self {
            anonymous_mode: false,
            redact_secrets_in_logs: true,
            network_quarantine_strict: false,
        }
    }
}

/// `[resources]` surface exposed over `flm-ffi` (`L84.I.1`).
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct ResourceBudgetConfig {
    /// Maximum host RSS memory cap in GiB.
    #[serde(default = "default_max_rss_gib")]
    pub max_rss_gib: u32,
    /// Reserved VRAM / unified memory headroom in MiB.
    #[serde(default = "default_vram_headroom_mib")]
    pub vram_headroom_mib: u32,
    /// Streaming `Class S` expert upload chunk size.
    #[serde(default = "default_class_s_chunk_size")]
    pub class_s_chunk_size: u32,
}

impl Default for ResourceBudgetConfig {
    fn default() -> Self {
        Self {
            max_rss_gib: DEFAULT_MAX_RSS_GIB,
            vram_headroom_mib: DEFAULT_VRAM_HEADROOM_MIB,
            class_s_chunk_size: DEFAULT_CLASS_S_CHUNK_SIZE,
        }
    }
}

/// Unified `[shell]`, `[privacy]`, and `[resources]` settings surface over `flm-ffi` (`L84.I.1`).
#[derive(Debug, Clone, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct WireAppConfig {
    /// `[shell]` execution configuration.
    #[serde(default)]
    pub shell: ShellConfig,
    /// `[privacy]` redaction and quarantine configuration.
    #[serde(default)]
    pub privacy: PrivacyConfig,
    /// `[resources]` memory and streaming chunk configuration.
    #[serde(default)]
    pub resources: ResourceBudgetConfig,
}

impl WireAppConfig {
    /// Extracts [`WireAppConfig`] from a canonical [`flm_config::FlmConfig`].
    ///
    /// # Errors
    /// Returns [`ChatError`] if any stored `[ext]` value cannot be converted.
    #[flutter_rust_bridge::frb(ignore)]
    pub fn from_flm_config(config: &FlmConfig) -> Result<Self, ChatError> {
        let ext_bool = |raw_key: &'static str| -> Result<Option<bool>, ChatError> {
            let key = ExtKey::<bool>::new(raw_key);
            key.get(&config.ext).map_err(Into::into)
        };
        let ext_u32 = |raw_key: &'static str| -> Result<Option<u32>, ChatError> {
            let key = ExtKey::<i64>::new(raw_key);
            let Some(val) = key.get(&config.ext)? else {
                return Ok(None);
            };
            u32::try_from(val)
                .map(Some)
                .map_err(|err| ChatError::InvalidArgument {
                    reason: format!("{raw_key} value {val} out of u32 range: {err}"),
                })
        };

        let default_engine = config
            .shell
            .default_engine
            .clone()
            .or_else(|| config.shell.shell_program.clone())
            .filter(|s| !s.trim().is_empty())
            .unwrap_or_else(default_shell_engine);

        let anonymous_mode = ext_bool(ext_key_privacy_anonymous_mode())?
            .unwrap_or_else(|| config.execution.default_mode.is_anonymous());
        let redact_secrets_in_logs = matches!(
            ext_bool(ext_key_privacy_redact_secrets())?,
            Some(true) | None
        );
        let network_quarantine_strict = ext_bool(ext_key_privacy_network_quarantine())?
            .unwrap_or(!config.network.allow_lan_access);

        let bytes_to_u32 =
            |raw_bytes: u64, divisor: u64, label: &'static str| -> Result<u32, ChatError> {
                let scaled = raw_bytes.div_euclid(divisor);
                u32::try_from(scaled).map_err(|err| ChatError::InvalidArgument {
                    reason: format!("{label} value {scaled} out of u32 range: {err}"),
                })
            };

        let max_rss_gib = match ext_u32(ext_key_resources_max_rss_gib())? {
            Some(v) => v,
            None => match config.memory.expert_cache_max_bytes {
                Some(b) => bytes_to_u32(
                    b.as_bytes(),
                    flm_config::memory::GIB_BYTES,
                    ext_key_resources_max_rss_gib(),
                )?,
                None => DEFAULT_MAX_RSS_GIB,
            },
        };
        let vram_headroom_mib = match ext_u32(ext_key_resources_vram_headroom_mib())? {
            Some(v) => v,
            None => match config.memory.host_reserve_bytes {
                Some(b) => bytes_to_u32(
                    b.as_bytes(),
                    flm_config::memory::MIB_BYTES,
                    ext_key_resources_vram_headroom_mib(),
                )?,
                None => DEFAULT_VRAM_HEADROOM_MIB,
            },
        };
        let class_s_chunk_size = match ext_u32(ext_key_resources_class_s_chunk_size())? {
            Some(v) => v,
            None => match config.memory.io_staging_bytes {
                Some(b) => bytes_to_u32(b.as_bytes(), 1, ext_key_resources_class_s_chunk_size())?,
                None => DEFAULT_CLASS_S_CHUNK_SIZE,
            },
        };

        Ok(Self {
            shell: ShellConfig {
                enabled_on_mobile: config.shell.enabled_on_mobile,
                full_shell: config.shell.full_shell,
                default_engine,
            },
            privacy: PrivacyConfig {
                anonymous_mode,
                redact_secrets_in_logs,
                network_quarantine_strict,
            },
            resources: ResourceBudgetConfig {
                max_rss_gib,
                vram_headroom_mib,
                class_s_chunk_size,
            },
        })
    }

    /// Extracts [`WireAppConfig`] from a [`ConfigOverviewSnapshot`].
    ///
    /// # Errors
    /// Propagates [`Self::from_flm_config`] errors.
    #[flutter_rust_bridge::frb(ignore)]
    pub fn from_snapshot(snapshot: &ConfigOverviewSnapshot) -> Result<Self, ChatError> {
        Self::from_flm_config(&snapshot.config)
    }

    /// Applies [`WireAppConfig`] onto a mutable [`flm_config::FlmConfig`] (`[shell]`, `[privacy]`, `[resources]`).
    ///
    /// # Errors
    /// Returns [`ChatError`] if validation or `[ext]` insertion fails.
    #[flutter_rust_bridge::frb(ignore)]
    pub fn apply_to_flm_config(&self, config: &mut FlmConfig) -> Result<(), ChatError> {
        config.shell.enabled_on_mobile = self.shell.enabled_on_mobile;
        config.shell.full_shell = self.shell.full_shell;
        let trimmed_engine = self.shell.default_engine.trim().to_owned();
        let is_termux = trimmed_engine.eq_ignore_ascii_case(flm_config::ShellConfig::ENGINE_TERMUX)
            || trimmed_engine.eq_ignore_ascii_case(flm_config::ShellConfig::ENGINE_TERMUX_BRIDGE)
            || trimmed_engine
                .eq_ignore_ascii_case(flm_config::ShellConfig::ENGINE_TERMUX_BRIDGE_COMPACT);
        config.shell.termux_bridge_enabled = is_termux;
        config.shell.default_engine = Some(trimmed_engine.clone());
        config.shell.shell_program = Some(trimmed_engine);

        if self.privacy.anonymous_mode {
            config.execution.default_mode = SessionExecutionMode::Anonymous;
        } else if config.execution.default_mode.is_anonymous() {
            config.execution.default_mode = SessionExecutionMode::Standard;
        }
        config.network.allow_lan_access = !self.privacy.network_quarantine_strict;

        config.memory.expert_cache_max_bytes = Some(flm_config::memory::ByteSize::gib(u64::from(
            self.resources.max_rss_gib.max(1),
        )));
        config.memory.host_reserve_bytes = Some(flm_config::memory::ByteSize::mib(u64::from(
            self.resources.vram_headroom_mib.max(1),
        )));
        config.memory.io_staging_bytes = Some(flm_config::memory::ByteSize::from_bytes(u64::from(
            self.resources.class_s_chunk_size.max(1),
        )));

        ExtKey::<bool>::new(ext_key_privacy_anonymous_mode())
            .set(&mut config.ext, self.privacy.anonymous_mode)?;
        ExtKey::<bool>::new(ext_key_privacy_redact_secrets())
            .set(&mut config.ext, self.privacy.redact_secrets_in_logs)?;
        ExtKey::<bool>::new(ext_key_privacy_network_quarantine())
            .set(&mut config.ext, self.privacy.network_quarantine_strict)?;

        ExtKey::<i64>::new(ext_key_resources_max_rss_gib())
            .set(&mut config.ext, i64::from(self.resources.max_rss_gib))?;
        ExtKey::<i64>::new(ext_key_resources_vram_headroom_mib())
            .set(&mut config.ext, i64::from(self.resources.vram_headroom_mib))?;
        ExtKey::<i64>::new(ext_key_resources_class_s_chunk_size()).set(
            &mut config.ext,
            i64::from(self.resources.class_s_chunk_size),
        )?;

        config.validate()?;
        Ok(())
    }

    /// Serializes this [`WireAppConfig`] into a TOML document with `[shell]`, `[privacy]`, and `[resources]`.
    ///
    /// # Errors
    /// Returns [`ChatError`] if TOML serialization fails.
    pub fn to_toml(&self) -> Result<String, ChatError> {
        toml::to_string_pretty(self).map_err(|err| ChatError::InvalidArgument {
            reason: format!("failed to serialize WireAppConfig to TOML: {err}"),
        })
    }

    /// Parses a [`WireAppConfig`] from either a `[shell]`/`[privacy]`/`[resources]` `config.toml`
    /// document or a canonical `FlmConfig` (`agent.toml`) document.
    ///
    /// # Errors
    /// Returns [`ChatError`] if the TOML syntax is malformed.
    pub fn from_toml(toml_text: &str) -> Result<Self, ChatError> {
        let table: toml::Table =
            toml::from_str(toml_text).map_err(|err| ChatError::InvalidArgument {
                reason: format!("invalid TOML in WireAppConfig::from_toml: {err}"),
            })?;
        let is_canonical_flm = table.contains_key("schema_version")
            || table.contains_key("execution")
            || table.contains_key("memory")
            || table.contains_key("ext");
        if is_canonical_flm {
            let flm_cfg = FlmConfig::from_toml(toml_text)?;
            return Self::from_flm_config(&flm_cfg);
        }
        let has_wire_sections = table.contains_key("privacy")
            || table.contains_key("resources")
            || table
                .get("shell")
                .and_then(toml::Value::as_table)
                .is_some_and(|s| s.contains_key("default_engine"));
        if has_wire_sections {
            toml::from_str::<Self>(toml_text).map_err(|err| ChatError::InvalidArgument {
                reason: format!("invalid WireAppConfig sections: {err}"),
            })
        } else {
            let flm_cfg = FlmConfig::from_toml(toml_text)?;
            Self::from_flm_config(&flm_cfg)
        }
    }

    /// Applies this [`WireAppConfig`] to an existing `FlmConfig` TOML document and returns the updated TOML.
    ///
    /// # Errors
    /// Returns [`ChatError`] if `base_toml` fails to parse or the updated config fails validation.
    pub fn apply_to_flm_toml(&self, base_toml: &str) -> Result<String, ChatError> {
        let mut cfg = if base_toml.trim().is_empty() {
            FlmConfig::default()
        } else {
            FlmConfig::from_toml(base_toml)?
        };
        self.apply_to_flm_config(&mut cfg)?;
        Ok(cfg.to_toml()?)
    }
}
