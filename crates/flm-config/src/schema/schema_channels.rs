//! Heartbeat, Inbound Webhook, and Messaging Channel configuration schemas (`Track L138.B.1` & `L138.F.1`).
//!
//! Companion to `docs/design/personal_assistant_and_channels.md` §3.1, §3.2, and §7.1–§7.2.

use std::{collections::BTreeMap, fmt, path::PathBuf};

use serde::{Deserialize, Deserializer, Serialize};

use crate::{error::ConfigError, schema::SessionExecutionMode};

/// Default heartbeat interval in seconds (`1800` = 30 minutes).
pub const DEFAULT_HEARTBEAT_INTERVAL_SECS: u64 = 1800;
/// Default relative path for the Markdown heartbeat checklist (`.flm/HEARTBEAT.md`).
pub const DEFAULT_HEARTBEAT_CHECKLIST_PATH: &str = ".flm/HEARTBEAT.md";
/// Default relative path for the Monty Python gatekeeper script (`.flm/heartbeat.py`).
pub const DEFAULT_HEARTBEAT_GATEKEEPER_SCRIPT: &str = ".flm/heartbeat.py";
/// Default target conversation identifier for heartbeat and webhook escalations (`"default"`).
pub const DEFAULT_HEARTBEAT_TARGET_CONVERSATION_ID: &str = "default";
/// Default HTTP header inspected for HMAC-SHA256 webhook signatures (`"x-flm-signature-256"`).
pub const DEFAULT_WEBHOOK_SIGNATURE_HEADER: &str = "x-flm-signature-256";
/// GitHub-compatible HTTP header for HMAC-SHA256 webhook signatures (`"x-hub-signature-256"`).
pub const GITHUB_WEBHOOK_SIGNATURE_HEADER: &str = "x-hub-signature-256";
/// Standard HTTP Authorization header name (`"authorization"`).
pub const WEBHOOK_AUTHORIZATION_HEADER: &str = "authorization";
/// Default Telegram long-polling timeout in seconds (`30`).
pub const DEFAULT_TELEGRAM_POLL_TIMEOUT_SECS: u64 = 30;
/// Default minimum interval in milliseconds between streaming message edits on messaging channels (`1000`).
pub const DEFAULT_CHANNEL_EDIT_DEBOUNCE_MS: u64 = 1000;
/// Hours in a standard UTC day (`24`).
pub const HOURS_PER_UTC_DAY: u8 = 24;
/// Seconds per hour (`3600`).
pub const SECS_PER_HOUR: u64 = 3600;
/// Milliseconds per second (`1000`).
pub const MS_PER_SEC: u64 = 1000;

const fn default_heartbeat_interval_secs() -> u64 {
    DEFAULT_HEARTBEAT_INTERVAL_SECS
}

fn default_heartbeat_checklist_path() -> Option<PathBuf> {
    (!DEFAULT_HEARTBEAT_CHECKLIST_PATH.is_empty())
        .then(|| PathBuf::from(DEFAULT_HEARTBEAT_CHECKLIST_PATH))
}

fn default_heartbeat_gatekeeper_script() -> Option<PathBuf> {
    (!DEFAULT_HEARTBEAT_GATEKEEPER_SCRIPT.is_empty())
        .then(|| PathBuf::from(DEFAULT_HEARTBEAT_GATEKEEPER_SCRIPT))
}

fn default_target_conversation_id() -> String {
    DEFAULT_HEARTBEAT_TARGET_CONVERSATION_ID.to_owned()
}

const fn default_webhook_enabled() -> bool {
    true
}

fn default_webhook_signature_header() -> String {
    DEFAULT_WEBHOOK_SIGNATURE_HEADER.to_owned()
}

const fn default_telegram_poll_timeout_secs() -> u64 {
    DEFAULT_TELEGRAM_POLL_TIMEOUT_SECS
}

const fn default_channel_edit_debounce_ms() -> u64 {
    DEFAULT_CHANNEL_EDIT_DEBOUNCE_MS
}

/// Parses a UTC quiet-hours range string such as `"22:00-07:00"` or `"22-7"` into `(start_hour, end_hour)`.
///
/// # Errors
/// Returns [`ConfigError::InvalidValue`] if the string is not a valid `HH[:MM]-HH[:MM]` UTC range in `0..=23`.
pub fn parse_quiet_hours_utc_str(raw: &str) -> Result<(u8, u8), ConfigError> {
    let trimmed = raw.trim();
    let Some((start_raw, end_raw)) = trimmed.split_once('-') else {
        return Err(ConfigError::InvalidValue {
            key: "heartbeat.quiet_hours_utc".to_owned(),
            value: raw.to_owned(),
            expected: "UTC hour range formatted as 'HH:MM-HH:MM' or [start_hour, end_hour]"
                .to_owned(),
        });
    };
    let parse_hour = |part: &str| -> Result<u8, ConfigError> {
        let hour_part = part.trim().split(':').next().unwrap_or("").trim();
        let hour: u8 = hour_part
            .parse()
            .map_err(|_err| ConfigError::InvalidValue {
                key: "heartbeat.quiet_hours_utc".to_owned(),
                value: raw.to_owned(),
                expected: "UTC hour integer in 0..=23".to_owned(),
            })?;
        if hour >= HOURS_PER_UTC_DAY {
            return Err(ConfigError::InvalidValue {
                key: "heartbeat.quiet_hours_utc".to_owned(),
                value: raw.to_owned(),
                expected: "UTC hour integer in 0..=23".to_owned(),
            });
        }
        Ok(hour)
    };
    Ok((parse_hour(start_raw)?, parse_hour(end_raw)?))
}

fn deserialize_quiet_hours_utc<'de, D>(deserializer: D) -> Result<Option<(u8, u8)>, D::Error>
where
    D: Deserializer<'de>,
{
    #[derive(Deserialize)]
    #[serde(untagged)]
    enum QuietHoursRepr {
        Pair((u8, u8)),
        Text(String),
    }

    let opt = Option::<QuietHoursRepr>::deserialize(deserializer)?;
    match opt {
        None => Ok(None),
        Some(QuietHoursRepr::Pair((start, end))) => {
            if start >= HOURS_PER_UTC_DAY || end >= HOURS_PER_UTC_DAY {
                return Err(serde::de::Error::custom(
                    "quiet_hours_utc hours must be in 0..=23",
                ));
            }
            Ok(Some((start, end)))
        }
        Some(QuietHoursRepr::Text(s)) => {
            if s.trim().is_empty() {
                return Ok(None);
            }
            parse_quiet_hours_utc_str(&s)
                .map(Some)
                .map_err(serde::de::Error::custom)
        }
    }
}

/// `[heartbeat]` two-stage proactive check-in configuration (`docs/design/personal_assistant_and_channels.md` §3.1).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HeartbeatConfig {
    /// Whether periodic two-stage heartbeat evaluation is enabled (`default: false`).
    #[serde(default)]
    pub enabled: bool,
    /// Interval between heartbeat ticks in seconds (`default: 1800`).
    #[serde(default = "default_heartbeat_interval_secs")]
    pub interval_secs: u64,
    /// Workspace-relative or absolute path to `.flm/HEARTBEAT.md` (`Stage 0B`).
    #[serde(default = "default_heartbeat_checklist_path")]
    pub checklist_path: Option<PathBuf>,
    /// Workspace-relative or absolute path to `.flm/heartbeat.py` (`Stage 0A`).
    #[serde(default = "default_heartbeat_gatekeeper_script")]
    pub gatekeeper_script: Option<PathBuf>,
    /// Optional UTC quiet-hours window `(start_hour_utc, end_hour_utc)` in `0..=23`.
    #[serde(
        default,
        deserialize_with = "deserialize_quiet_hours_utc",
        skip_serializing_if = "Option::is_none"
    )]
    pub quiet_hours_utc: Option<(u8, u8)>,
    /// Target conversation identifier woken when Stage 0 emits `action == "wake"`.
    #[serde(default = "default_target_conversation_id")]
    pub target_conversation_id: String,
}

impl Default for HeartbeatConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            interval_secs: DEFAULT_HEARTBEAT_INTERVAL_SECS,
            checklist_path: default_heartbeat_checklist_path(),
            gatekeeper_script: default_heartbeat_gatekeeper_script(),
            quiet_hours_utc: None,
            target_conversation_id: default_target_conversation_id(),
        }
    }
}

impl HeartbeatConfig {
    /// Returns `true` if `self` equals [`Self::default`].
    #[must_use]
    pub fn is_default(&self) -> bool {
        *self == Self::default()
    }

    /// Returns `true` if `hour_utc` (`0..=23`) falls inside `self.quiet_hours_utc`.
    ///
    /// Supports both same-day windows (e.g. `(9, 17)`) and overnight windows crossing midnight (e.g. `(22, 7)`).
    #[must_use]
    pub const fn is_in_quiet_hours_utc(&self, hour_utc: u8) -> bool {
        let Some((start, end)) = self.quiet_hours_utc else {
            return false;
        };
        let hour = hour_utc % HOURS_PER_UTC_DAY;
        if start == end {
            false
        } else if start < end {
            hour >= start && hour < end
        } else {
            hour >= start || hour < end
        }
    }

    /// Returns `true` if the timestamp `unix_ms` falls inside `self.quiet_hours_utc`.
    #[must_use]
    pub const fn is_quiet_at_unix_ms(&self, unix_ms: u64) -> bool {
        let total_hours = unix_ms.wrapping_div(MS_PER_SEC).wrapping_div(SECS_PER_HOUR);
        let hour_u64 = total_hours.wrapping_rem(HOURS_PER_UTC_DAY as u64);
        let hour_utc = hour_u64.to_le_bytes()[0];
        self.is_in_quiet_hours_utc(hour_utc)
    }
}

/// Cryptographic authentication policy for an inbound webhook endpoint (`L138.B.1`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum WebhookAuthPolicy {
    /// Constant-time HMAC-SHA256 signature verification over the raw HTTP request body bytes.
    HmacSha256 {
        /// Secret key name in `SecretStore` / environment.
        secret_key_name: String,
        /// HTTP header carrying the hex-encoded HMAC-SHA256 digest (`"x-hub-signature-256"` or `"x-flm-signature-256"`).
        #[serde(default = "default_webhook_signature_header")]
        signature_header: String,
    },
    /// Constant-time Bearer token verification against `Authorization: Bearer <token>`.
    BearerToken {
        /// Secret key name in `SecretStore` / environment.
        secret_key_name: String,
    },
}

/// `[webhooks.<hook_id>]` inbound webhook endpoint configuration (`docs/design/personal_assistant_and_channels.md` §3.2).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WebhookEndpointConfig {
    /// Whether this webhook endpoint is active (`default: true`).
    #[serde(default = "default_webhook_enabled")]
    pub enabled: bool,
    /// Explicit authentication policy (`HmacSha256` or `BearerToken`).
    /// When `None`, derived from `secret_key_name` and `signature_header`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub auth: Option<WebhookAuthPolicy>,
    /// Secret key name in `SecretStore` or environment variables.
    #[serde(default)]
    pub secret_key_name: String,
    /// HTTP header inspected for the signature or `"authorization"` for Bearer token auth.
    #[serde(default = "default_webhook_signature_header")]
    pub signature_header: String,
    /// Target conversation identifier to deliver the quarantined webhook payload into.
    #[serde(default = "default_target_conversation_id")]
    pub target_conversation_id: String,
    /// Optional explicit allowlist of tool names permitted on turns triggered by this webhook.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub allowed_tools_override: Option<Vec<String>>,
}

impl Default for WebhookEndpointConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            auth: None,
            secret_key_name: String::new(),
            signature_header: default_webhook_signature_header(),
            target_conversation_id: default_target_conversation_id(),
            allowed_tools_override: None,
        }
    }
}

impl WebhookEndpointConfig {
    /// Creates an HMAC-SHA256 authenticated [`WebhookEndpointConfig`].
    #[must_use]
    pub fn hmac_sha256(
        secret_key_name: impl Into<String>,
        signature_header: impl Into<String>,
    ) -> Self {
        let secret = secret_key_name.into();
        let header = signature_header.into();
        Self {
            enabled: true,
            auth: Some(WebhookAuthPolicy::HmacSha256 {
                secret_key_name: secret.clone(),
                signature_header: header.clone(),
            }),
            secret_key_name: secret,
            signature_header: header,
            target_conversation_id: default_target_conversation_id(),
            allowed_tools_override: None,
        }
    }

    /// Creates a Bearer-token authenticated [`WebhookEndpointConfig`].
    #[must_use]
    pub fn bearer_token(secret_key_name: impl Into<String>) -> Self {
        let secret = secret_key_name.into();
        Self {
            enabled: true,
            auth: Some(WebhookAuthPolicy::BearerToken {
                secret_key_name: secret.clone(),
            }),
            secret_key_name: secret,
            signature_header: WEBHOOK_AUTHORIZATION_HEADER.to_owned(),
            target_conversation_id: default_target_conversation_id(),
            allowed_tools_override: None,
        }
    }

    /// Overrides the target conversation ID.
    #[must_use]
    pub fn with_target_conversation_id(mut self, conv_id: impl Into<String>) -> Self {
        self.target_conversation_id = conv_id.into();
        self
    }

    /// Overrides the allowed tool names for turns triggered by this webhook.
    #[must_use]
    pub fn with_allowed_tools_override(mut self, tools: Vec<String>) -> Self {
        self.allowed_tools_override = Some(tools);
        self
    }

    /// Resolves the effective [`WebhookAuthPolicy`] for this endpoint.
    #[must_use]
    pub fn effective_auth_policy(&self) -> WebhookAuthPolicy {
        if let Some(ref policy) = self.auth {
            return policy.clone();
        }
        if self
            .signature_header
            .eq_ignore_ascii_case(WEBHOOK_AUTHORIZATION_HEADER)
            || self.signature_header.eq_ignore_ascii_case("bearer")
        {
            WebhookAuthPolicy::BearerToken {
                secret_key_name: self.secret_key_name.clone(),
            }
        } else {
            WebhookAuthPolicy::HmacSha256 {
                secret_key_name: self.secret_key_name.clone(),
                signature_header: self.signature_header.clone(),
            }
        }
    }
}

/// Validates that `allowed_sender_ids` is non-empty for an enabled messaging channel (`docs/design/personal_assistant_and_channels.md` §7.2).
///
/// # Errors
/// Returns [`ConfigError::InvalidValue`] if `allowed_sender_ids` is empty or contains only blank strings.
pub fn validate_channel_sender_allowlist(
    channel_name: &str,
    allowed_sender_ids: &[String],
) -> Result<(), ConfigError> {
    if !allowed_sender_ids.iter().any(|id| !id.trim().is_empty()) {
        return Err(ConfigError::InvalidValue {
            key: format!("channels.{channel_name}.allowed_sender_ids"),
            value: "[]".to_owned(),
            expected: format!(
                "channels.{channel_name}.allowed_sender_ids must list at least one authorized sender ID"
            ),
        });
    }
    Ok(())
}

/// `[channels.telegram]` official Telegram Bot API adapter configuration (`L138.F.1`).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TelegramChannelConfig {
    /// Whether the Telegram channel adapter is enabled.
    #[serde(default)]
    pub enabled: bool,
    /// Name of the secret holding the Telegram bot token (`TELEGRAM_BOT_TOKEN`).
    #[serde(default)]
    pub bot_token_secret: String,
    /// Mandatory non-empty list of authorized Telegram user/sender IDs.
    #[serde(default)]
    pub allowed_sender_ids: Vec<String>,
    /// Default execution mode for conversations started from Telegram.
    #[serde(default)]
    pub default_execution_mode: SessionExecutionMode,
    /// Optional custom Telegram Bot API base URL.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub api_base_url: Option<String>,
    /// Long-polling `getUpdates` timeout in seconds (`default: 30`).
    #[serde(default = "default_telegram_poll_timeout_secs")]
    pub poll_timeout_secs: u64,
    /// Minimum interval between streaming message edits in milliseconds (`default: 1000`).
    #[serde(default = "default_channel_edit_debounce_ms")]
    pub edit_debounce_ms: u64,
}

impl TelegramChannelConfig {
    /// Validates that `allowed_sender_ids` is non-empty.
    ///
    /// # Errors
    /// Returns [`ConfigError`] when `allowed_sender_ids` is empty.
    pub fn validate(&self) -> Result<(), ConfigError> {
        validate_channel_sender_allowlist("telegram", &self.allowed_sender_ids)
    }

    /// Returns `true` if `sender_id` is in `self.allowed_sender_ids`.
    #[must_use]
    pub fn is_sender_allowed(&self, sender_id: &str) -> bool {
        let trimmed = sender_id.trim();
        !trimmed.is_empty()
            && self
                .allowed_sender_ids
                .iter()
                .any(|id| id.trim() == trimmed)
    }
}

/// `[channels.slack]` Slack Socket Mode / Events API adapter configuration (`L138.F.1`).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SlackChannelConfig {
    /// Whether the Slack channel adapter is enabled.
    #[serde(default)]
    pub enabled: bool,
    /// Secret name for the Slack bot token (`xoxb-...`).
    #[serde(default)]
    pub bot_token_secret: String,
    /// Secret name for the Slack app-level Socket Mode token (`xapp-...`).
    #[serde(default)]
    pub app_token_secret: String,
    /// Optional secret name for Slack request signing verification.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub signing_secret: Option<String>,
    /// Mandatory non-empty list of authorized Slack user IDs.
    #[serde(default)]
    pub allowed_sender_ids: Vec<String>,
    /// Default execution mode for Slack turns.
    #[serde(default)]
    pub default_execution_mode: SessionExecutionMode,
    /// Minimum interval between streaming message edits in milliseconds (`default: 1000`).
    #[serde(default = "default_channel_edit_debounce_ms")]
    pub edit_debounce_ms: u64,
}

impl SlackChannelConfig {
    /// Validates that `allowed_sender_ids` is non-empty.
    ///
    /// # Errors
    /// Returns [`ConfigError`] when `allowed_sender_ids` is empty.
    pub fn validate(&self) -> Result<(), ConfigError> {
        validate_channel_sender_allowlist("slack", &self.allowed_sender_ids)
    }

    /// Returns `true` if `sender_id` is in `self.allowed_sender_ids`.
    #[must_use]
    pub fn is_sender_allowed(&self, sender_id: &str) -> bool {
        let trimmed = sender_id.trim();
        !trimmed.is_empty()
            && self
                .allowed_sender_ids
                .iter()
                .any(|id| id.trim() == trimmed)
    }
}

/// `[channels.discord]` Discord Gateway WebSocket + Interactions adapter configuration (`L138.F.1`).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DiscordChannelConfig {
    /// Whether the Discord channel adapter is enabled.
    #[serde(default)]
    pub enabled: bool,
    /// Secret name for the Discord bot token.
    #[serde(default)]
    pub bot_token_secret: String,
    /// Optional Discord application ID.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub application_id: Option<String>,
    /// Optional Ed25519 public key for Discord webhook interaction verification.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub public_key: Option<String>,
    /// Mandatory non-empty list of authorized Discord user snowflakes.
    #[serde(default)]
    pub allowed_sender_ids: Vec<String>,
    /// Default execution mode for Discord turns.
    #[serde(default)]
    pub default_execution_mode: SessionExecutionMode,
    /// Minimum interval between streaming message edits in milliseconds (`default: 1000`).
    #[serde(default = "default_channel_edit_debounce_ms")]
    pub edit_debounce_ms: u64,
}

impl DiscordChannelConfig {
    /// Validates that `allowed_sender_ids` is non-empty.
    ///
    /// # Errors
    /// Returns [`ConfigError`] when `allowed_sender_ids` is empty.
    pub fn validate(&self) -> Result<(), ConfigError> {
        validate_channel_sender_allowlist("discord", &self.allowed_sender_ids)
    }

    /// Returns `true` if `sender_id` is in `self.allowed_sender_ids`.
    #[must_use]
    pub fn is_sender_allowed(&self, sender_id: &str) -> bool {
        let trimmed = sender_id.trim();
        !trimmed.is_empty()
            && self
                .allowed_sender_ids
                .iter()
                .any(|id| id.trim() == trimmed)
    }
}

/// `[channels.webhook_chat]` generic inbound/outbound JSON chat webhook configuration (`L138.F.1`).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GenericWebhookChannelConfig {
    /// Whether the generic webhook chat channel is enabled.
    #[serde(default)]
    pub enabled: bool,
    /// Outbound HTTP URL where bot replies and interactive cards are `POSTed`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub outbound_url: Option<String>,
    /// Secret name for HMAC-SHA256 verification of inbound chat events.
    #[serde(default)]
    pub secret_key_name: String,
    /// HTTP header carrying the HMAC-SHA256 signature.
    #[serde(default = "default_webhook_signature_header")]
    pub signature_header: String,
    /// Mandatory non-empty list of authorized external sender IDs.
    #[serde(default)]
    pub allowed_sender_ids: Vec<String>,
    /// Default execution mode for generic webhook chat turns.
    #[serde(default)]
    pub default_execution_mode: SessionExecutionMode,
    /// Minimum interval between streaming message edits in milliseconds (`default: 1000`).
    #[serde(default = "default_channel_edit_debounce_ms")]
    pub edit_debounce_ms: u64,
}

impl GenericWebhookChannelConfig {
    /// Validates that `allowed_sender_ids` is non-empty.
    ///
    /// # Errors
    /// Returns [`ConfigError`] when `allowed_sender_ids` is empty.
    pub fn validate(&self) -> Result<(), ConfigError> {
        validate_channel_sender_allowlist("webhook_chat", &self.allowed_sender_ids)
    }

    /// Returns `true` if `sender_id` is in `self.allowed_sender_ids`.
    #[must_use]
    pub fn is_sender_allowed(&self, sender_id: &str) -> bool {
        let trimmed = sender_id.trim();
        !trimmed.is_empty()
            && self
                .allowed_sender_ids
                .iter()
                .any(|id| id.trim() == trimmed)
    }
}

/// `[channels]` top-level messaging bot gateway configuration table (`docs/design/personal_assistant_and_channels.md` §7.1–§7.2).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ChannelConfig {
    /// Telegram Bot API (`getUpdates` / `sendMessage`) configuration.
    #[serde(default)]
    pub telegram: TelegramChannelConfig,
    /// Slack Socket Mode / Events API configuration.
    #[serde(default)]
    pub slack: SlackChannelConfig,
    /// Discord Gateway / Interactions configuration.
    #[serde(default)]
    pub discord: DiscordChannelConfig,
    /// Generic JSON webhook chat adapter (Matrix, Mattermost, Google Chat).
    #[serde(default)]
    pub webhook_chat: GenericWebhookChannelConfig,
    /// Additional named generic webhook chat adapters.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub custom: BTreeMap<String, GenericWebhookChannelConfig>,
}

impl ChannelConfig {
    /// Returns `true` if `self` equals [`Self::default`].
    #[must_use]
    pub fn is_default(&self) -> bool {
        *self == Self::default()
    }

    /// Validates all enabled channel configurations (`allowed_sender_ids` must be non-empty).
    ///
    /// # Errors
    /// Returns [`ConfigError`] if any enabled channel has an empty `allowed_sender_ids`.
    pub fn validate_enabled(&self) -> Result<(), ConfigError> {
        if self.telegram.enabled {
            self.telegram.validate()?;
        }
        if self.slack.enabled {
            self.slack.validate()?;
        }
        if self.discord.enabled {
            self.discord.validate()?;
        }
        if self.webhook_chat.enabled {
            self.webhook_chat.validate()?;
        }
        for (name, cfg) in &self.custom {
            if cfg.enabled {
                validate_channel_sender_allowlist(name, &cfg.allowed_sender_ids)?;
            }
        }
        Ok(())
    }
}

/// Priority level for an escalated [`InboxMessage`] (`L138.B.1`).
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default, Serialize, Deserialize,
)]
#[serde(rename_all = "snake_case")]
pub enum InboxPriority {
    /// Low-priority background informational item.
    Low,
    /// Normal priority item.
    #[default]
    Normal,
    /// High-priority item that wakes the target conversation (`heartbeat_wake`).
    High,
    /// Critical/urgent alert.
    Urgent,
}

impl InboxPriority {
    /// Returns the static string label of this priority.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Low => "low",
            Self::Normal => "normal",
            Self::High => "high",
            Self::Urgent => "urgent",
        }
    }
}

impl fmt::Display for InboxPriority {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Structured escalation message pushed into `AgentInbox` when Stage 0 heartbeat returns `"wake"` (`L138.B.1`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct InboxMessage {
    /// Sender identifier (`"heartbeat"`).
    pub from: String,
    /// Subject discriminator (`"heartbeat_wake"`).
    pub subject: String,
    /// Escalation reason body from Stage 0.
    pub body: String,
    /// Priority tier (`InboxPriority::High`).
    pub priority: InboxPriority,
    /// Target conversation identifier woken by this message.
    pub target_conversation_id: String,
}

/// Decision action emitted by Stage 0 of the two-stage heartbeat loop (`L138.B.1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HeartbeatAction {
    /// Gatekeeper reported `"ok"` (`0` main-model tokens consumed).
    Ok,
    /// Checklist triage reported `"none"` (`0` main-model tokens consumed).
    None,
    /// Gatekeeper or checklist triage requested main-agent escalation (`"wake"`).
    Wake,
}

impl HeartbeatAction {
    /// Returns `true` if this action escalates to Stage 1 (`Self::Wake`).
    #[must_use]
    pub const fn should_wake(self) -> bool {
        matches!(self, Self::Wake)
    }

    /// Returns the canonical wire string (`"ok"`, `"none"`, or `"wake"`).
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Ok => "ok",
            Self::None => "none",
            Self::Wake => "wake",
        }
    }
}

/// Stage 0 evaluation pathway used during a heartbeat tick (`L138.B.1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HeartbeatStage0Mode {
    /// Mode A: executed `.flm/heartbeat.py` inside the `< 2 MiB` `Monty` Python sandbox (`0` LLM tokens).
    PythonGatekeeper,
    /// Mode B: evaluated `.flm/HEARTBEAT.md` on `ModelTierSlot::Tiny` (`max_tokens = 64`, `0` main-model tokens).
    TinyChecklist,
    /// Neither gatekeeper script nor checklist required wakeup.
    NoOp,
}

/// Structured output from Stage 0 of the two-stage heartbeat evaluator (`L138.B.1`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HeartbeatStage0Output {
    /// Parsed decision (`Ok`, `None`, or `Wake`).
    pub action: HeartbeatAction,
    /// Raw status/action string (`"ok"`, `"none"`, `"wake"`).
    pub status: String,
    /// Escalation reason when `action == HeartbeatAction::Wake`.
    pub reason: Option<String>,
    /// Stage 0 execution pathway (`PythonGatekeeper`, `TinyChecklist`, or `NoOp`).
    pub mode: HeartbeatStage0Mode,
    /// Number of `ModelTierSlot::Tiny` calls made (`0` in Mode A, `1` in Mode B).
    pub tiny_model_calls: usize,
    /// Number of main (`Standard`/`Thinking`/`Large`) model calls made (`0` in Stage 0).
    pub main_model_calls: usize,
    /// Peak sandbox memory observed in bytes (for Mode A `Monty` Python gatekeeper).
    pub peak_memory_bytes: usize,
}

/// Complete outcome of a single two-stage heartbeat tick (`L138.B.1`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HeartbeatTickOutcome {
    /// Whether `[heartbeat].enabled` was `true`.
    pub enabled: bool,
    /// Whether this tick was suppressed because the current UTC hour fell inside `quiet_hours_utc`.
    pub suppressed_by_quiet_hours: bool,
    /// Stage 0 gatekeeper/checklist output, when evaluated.
    pub stage0: Option<HeartbeatStage0Output>,
    /// Whether Stage 1 pushed a high-priority wakeup into `AgentInbox`.
    pub escalated_to_inbox: bool,
    /// Structured `InboxMessage` (`from: "heartbeat"`, `subject: "heartbeat_wake"`, `priority: High`) when escalated.
    pub inbox_message: Option<InboxMessage>,
    /// Durable message ID returned by `AgentInbox::deliver` when escalated.
    pub durable_msg_id: Option<String>,
    /// Total `ModelTierSlot::Tiny` calls made during the tick.
    pub tiny_model_calls: usize,
    /// Total main-model calls made during the tick (`0` when Stage 0 returns `ok`/`none` or during quiet hours).
    pub main_model_calls: usize,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::FlmConfig;

    #[test]
    fn test_heartbeat_quiet_hours_and_webhook_channel_validation() {
        let hb = HeartbeatConfig {
            enabled: true,
            interval_secs: 600,
            quiet_hours_utc: Some((22, 7)),
            ..HeartbeatConfig::default()
        };
        assert!(
            hb.is_in_quiet_hours_utc(23)
                && hb.is_in_quiet_hours_utc(2)
                && !hb.is_in_quiet_hours_utc(12)
        );

        let wh = WebhookEndpointConfig::hmac_sha256("GH_SECRET", "x-hub-signature-256");
        assert!(matches!(
            wh.effective_auth_policy(),
            WebhookAuthPolicy::HmacSha256 { .. }
        ));

        let mut ch = ChannelConfig::default();
        ch.telegram.enabled = true;
        ch.telegram.bot_token_secret = "TG_BOT_TOKEN".to_owned();
        assert!(ch.validate_enabled().is_err());
        ch.telegram.allowed_sender_ids = vec!["user_42".to_owned()];
        assert!(ch.validate_enabled().is_ok());

        let toml_doc = "[heartbeat]\nenabled = true\ninterval_secs = 900\nquiet_hours_utc = [22, 7]\ntarget_conversation_id = \"conv_hb\"\n\n[webhooks.github]\nenabled = true\nsecret_key_name = \"GITHUB_SECRET\"\nsignature_header = \"x-hub-signature-256\"\ntarget_conversation_id = \"conv_gh\"\nallowed_tools_override = [\"shell\"]\n\n[channels.telegram]\nenabled = true\nbot_token_secret = \"TG_BOT_TOKEN\"\nallowed_sender_ids = [\"1001\", \"2002\"]\n";
        let cfg = FlmConfig::from_toml(toml_doc).expect("parse FlmConfig with L138 sections");
        assert!(
            cfg.heartbeat.enabled
                && cfg.heartbeat.interval_secs == 900
                && cfg.webhooks.len() == 1
                && cfg.channels.telegram.enabled
        );
    }
}
