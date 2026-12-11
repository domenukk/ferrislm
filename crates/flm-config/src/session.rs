//! `[session]` — what the app restores after a reload, quit or crash.
//!
//! Design: `docs/design/persistence_and_resume.md` §4.1. The policy is a
//! first-class setting so it participates in precedence, provenance and the `ConfigPatch`
//! surface like every other option.

use std::{fmt, str::FromStr};

use serde::{Deserialize, Serialize};

use crate::error::ConfigError;

/// Dotted key of the autoresume policy, used in provenance and error messages.
pub const SESSION_AUTORESUME_KEY: &str = "session.autoresume";
/// Dotted key of the resume age limit, used in provenance and error messages.
pub const SESSION_RESUME_MAX_AGE_KEY: &str = "session.resume_max_age_secs";
/// Dotted key of the default `LoRA` adapter seeded onto newly created conversations (`L82.B`).
pub const SESSION_DEFAULT_ADAPTER_KEY: &str = "session.default_adapter";

/// Default upper age of an in-flight turn that is still eligible for resume: one day.
pub const DEFAULT_RESUME_MAX_AGE_SECS: u64 = 86_400;
/// Default fixed-point `LoRA` adapter scale in milli-units (`1000` = `1.0`, `L82.B`).
pub const DEFAULT_ADAPTER_SCALE_MILLI: u32 = 1_000;

/// Strongly-typed identity of a `LoRA` adapter attached to a conversation scope (`L82.B`).
///
/// Deserializes from either a compact string (`"lora-sql-v1"`) or a structured table/object
/// (`{ adapter_id = "lora-sql-v1", sha256_hex = "...", scale_milli = 1000 }`).
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct AdapterIdentity {
    /// Canonical adapter identifier (e.g. `"lora-sql-v1"`).
    pub adapter_id: String,
    /// Optional 64-character hex SHA-256 digest of the adapter weights.
    pub sha256_hex: Option<String>,
    /// Fixed-point adapter scale in milli-units (`1000` = `1.0`).
    pub scale_milli: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(untagged)]
enum AdapterIdentityWire {
    Id(String),
    Structured {
        adapter_id: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        sha256_hex: Option<String>,
        #[serde(default = "default_adapter_scale_milli")]
        scale_milli: u32,
    },
}

const fn default_adapter_scale_milli() -> u32 {
    DEFAULT_ADAPTER_SCALE_MILLI
}

impl AdapterIdentity {
    /// Creates a new [`AdapterIdentity`] with unit scale (`1000` milli-units) and no explicit SHA-256 digest.
    #[must_use]
    pub fn new(adapter_id: impl Into<String>) -> Self {
        Self {
            adapter_id: adapter_id.into(),
            sha256_hex: None,
            scale_milli: DEFAULT_ADAPTER_SCALE_MILLI,
        }
    }

    /// Creates a new [`AdapterIdentity`] with an explicit SHA-256 hex digest and scale (`milli-units`).
    #[must_use]
    pub fn with_digest_and_scale(
        adapter_id: impl Into<String>,
        sha256_hex: impl Into<String>,
        scale_milli: u32,
    ) -> Self {
        Self {
            adapter_id: adapter_id.into(),
            sha256_hex: Some(sha256_hex.into()),
            scale_milli,
        }
    }

    /// Returns the adapter identifier string slice.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.adapter_id
    }

    /// Returns `true` if the adapter identifier is empty or whitespace-only.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.adapter_id.trim().is_empty()
    }

    /// Computes a deterministic 64-bit FNV-1a fingerprint incorporating `adapter_id`, `sha256_hex`, and `scale_milli`.
    #[must_use]
    pub fn prefix_fingerprint(&self) -> u64 {
        let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
        for &b in self.adapter_id.as_bytes() {
            hash ^= u64::from(b);
            hash = hash.wrapping_mul(0x0100_0000_01b3);
        }
        hash ^= 0xff;
        hash = hash.wrapping_mul(0x0100_0000_01b3);
        if let Some(ref digest) = self.sha256_hex {
            for &b in digest.as_bytes() {
                hash ^= u64::from(b);
                hash = hash.wrapping_mul(0x0100_0000_01b3);
            }
        }
        for b in self.scale_milli.to_le_bytes() {
            hash ^= u64::from(b);
            hash = hash.wrapping_mul(0x0100_0000_01b3);
        }
        hash
    }
}

impl fmt::Display for AdapterIdentity {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.adapter_id)
    }
}

impl From<&str> for AdapterIdentity {
    fn from(s: &str) -> Self {
        Self::new(s)
    }
}

impl From<String> for AdapterIdentity {
    fn from(s: String) -> Self {
        Self::new(s)
    }
}

impl Serialize for AdapterIdentity {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: serde::Serializer,
    {
        if self.sha256_hex.is_none() && self.scale_milli == DEFAULT_ADAPTER_SCALE_MILLI {
            serializer.serialize_str(&self.adapter_id)
        } else {
            let wire = AdapterIdentityWire::Structured {
                adapter_id: self.adapter_id.clone(),
                sha256_hex: self.sha256_hex.clone(),
                scale_milli: self.scale_milli,
            };
            wire.serialize(serializer)
        }
    }
}

impl<'de> Deserialize<'de> for AdapterIdentity {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        let wire = AdapterIdentityWire::deserialize(deserializer)?;
        match wire {
            AdapterIdentityWire::Id(id) => Ok(Self::new(id)),
            AdapterIdentityWire::Structured {
                adapter_id,
                sha256_hex,
                scale_milli,
            } => Ok(Self {
                adapter_id,
                sha256_hex,
                scale_milli,
            }),
        }
    }
}

/// Wire spelling of [`AutoresumePolicy::Off`].
pub const AUTORESUME_OFF_STR: &str = "off";
/// Wire spelling of [`AutoresumePolicy::RestoreView`].
pub const AUTORESUME_RESTORE_VIEW_STR: &str = "restore_view";
/// Wire spelling of [`AutoresumePolicy::ResumePrompt`].
pub const AUTORESUME_RESUME_PROMPT_STR: &str = "resume_prompt";
/// Wire spelling of [`AutoresumePolicy::ContinueOutput`].
pub const AUTORESUME_CONTINUE_OUTPUT_STR: &str = "continue_output";

/// Coarse platform class that selects the built-in autoresume default.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum HostPlatformClass {
    /// Linux, macOS, Windows: fast local disk, KV snapshots are cheap to restore.
    Desktop,
    /// Android, iOS: constrained I/O budget on cold start.
    Mobile,
    /// Browser (`wasm32`): OPFS-backed, no mmap KV snapshots.
    Web,
}

impl HostPlatformClass {
    /// Platform class of the running binary, decided at compile time.
    #[must_use]
    pub const fn current() -> Self {
        if cfg!(target_arch = "wasm32") {
            Self::Web
        } else if cfg!(any(target_os = "android", target_os = "ios")) {
            Self::Mobile
        } else {
            Self::Desktop
        }
    }
}

/// How much of an interrupted session is brought back on the next start.
///
/// Ordered from least to most restoration; see the resume ladder in design §4.2.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AutoresumePolicy {
    /// Restore nothing; in-flight turns are marked interrupted.
    Off,
    /// Reopen the last conversation, draft and scroll position only.
    RestoreView,
    /// Additionally regenerate the interrupted turn from its last user prompt.
    ResumePrompt,
    /// Additionally continue the interrupted assistant output token-exactly when possible.
    ContinueOutput,
}

impl AutoresumePolicy {
    /// Built-in default for `platform` (design §4.1): desktops continue the output, mobile and
    /// web fall back to regenerating from the prompt because KV snapshot restore is too costly.
    #[must_use]
    pub const fn platform_default(platform: HostPlatformClass) -> Self {
        match platform {
            HostPlatformClass::Desktop => Self::ContinueOutput,
            HostPlatformClass::Mobile | HostPlatformClass::Web => Self::ResumePrompt,
        }
    }

    /// Canonical wire spelling used in `agent.toml`, the CLI and FFI.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Off => AUTORESUME_OFF_STR,
            Self::RestoreView => AUTORESUME_RESTORE_VIEW_STR,
            Self::ResumePrompt => AUTORESUME_RESUME_PROMPT_STR,
            Self::ContinueOutput => AUTORESUME_CONTINUE_OUTPUT_STR,
        }
    }

    /// Every policy in ladder order, for pickers and `flm config` help output.
    pub const ALL: [Self; 4] = [
        Self::Off,
        Self::RestoreView,
        Self::ResumePrompt,
        Self::ContinueOutput,
    ];

    /// Whether the interrupted turn itself is re-driven (not just the view).
    #[must_use]
    pub const fn regenerates_turn(self) -> bool {
        matches!(self, Self::ResumePrompt | Self::ContinueOutput)
    }
}

impl Default for AutoresumePolicy {
    fn default() -> Self {
        Self::platform_default(HostPlatformClass::current())
    }
}

impl fmt::Display for AutoresumePolicy {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for AutoresumePolicy {
    type Err = ConfigError;

    fn from_str(raw: &str) -> Result<Self, Self::Err> {
        Self::ALL
            .into_iter()
            .find(|policy| policy.as_str() == raw)
            .ok_or_else(|| ConfigError::InvalidValue {
                key: SESSION_AUTORESUME_KEY.to_owned(),
                value: raw.to_owned(),
                expected: format!("one of {}", Self::ALL.map(Self::as_str).join(", ")),
            })
    }
}

/// Default tool execution timeout in seconds (`30s`, `L75.J.5`).
pub const DEFAULT_TOOL_TIMEOUT_SECS: u64 = 30;

/// Default tool execution timeout (`30s`, `L75.J.5`).
pub const DEFAULT_TOOL_TIMEOUT: std::time::Duration =
    std::time::Duration::from_secs(DEFAULT_TOOL_TIMEOUT_SECS);

/// Default shell tool execution timeout (`30s`, `L75.J.5`, `L80.F.5`).
pub const DEFAULT_SHELL_TIMEOUT: std::time::Duration = DEFAULT_TOOL_TIMEOUT;

/// Default maximum agent loop steps per turn (`25`, `L75.J.5`).
pub const DEFAULT_MAX_TURN_STEPS: usize = 25;

/// Default token stride between durable generation checkpoints (`16`, `L75.J.5`).
pub const CHECKPOINT_STRIDE: usize = 16;

/// Default UI session state persistence debounce interval in milliseconds (`250 ms`, `L75.J.5`).
pub const SESSION_STATE_DEBOUNCE_MS: u64 = 250;

/// Default synchronous tool wait threshold before upgrading to async inbox job (`2500 ms`, `L75.J.5`).
pub const DEFAULT_ASYNC_UPGRADE_THRESHOLD_MS: u64 = 2_500;

/// Default maximum cleanup/summary steps permitted after user cancellation (`1`, `L75.J.5`).
pub const MAX_POST_CANCEL_STEPS: usize = 1;

/// `[agent]` table exposing runtime loop, tool timeout, and async upgrade tunables (`L75.J.5`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AgentTunablesConfig {
    /// Default tool execution timeout in seconds (`DEFAULT_TOOL_TIMEOUT_SECS`).
    #[serde(default = "default_tool_timeout_secs", alias = "tool_timeout")]
    pub tool_timeout_secs: u64,
    /// Maximum number of agent loop steps per turn (`DEFAULT_MAX_TURN_STEPS`).
    #[serde(default = "default_max_turn_steps")]
    pub max_turn_steps: usize,
    /// Token stride between durable generation checkpoints (`CHECKPOINT_STRIDE`).
    #[serde(default = "default_checkpoint_stride")]
    pub checkpoint_stride: usize,
    /// Debounce interval in milliseconds for session state writes (`SESSION_STATE_DEBOUNCE_MS`).
    #[serde(default = "default_session_state_debounce_ms")]
    pub session_state_debounce_ms: u64,
    /// Threshold in milliseconds before a blocking tool call upgrades to an async job (`DEFAULT_ASYNC_UPGRADE_THRESHOLD_MS`).
    #[serde(default = "default_async_upgrade_threshold_ms")]
    pub async_upgrade_threshold_ms: u64,
    /// Maximum steps permitted after cancellation (`MAX_POST_CANCEL_STEPS`).
    #[serde(default = "default_max_post_cancel_steps")]
    pub max_post_cancel_steps: usize,
}

const fn default_tool_timeout_secs() -> u64 {
    DEFAULT_TOOL_TIMEOUT_SECS
}

const fn default_max_turn_steps() -> usize {
    DEFAULT_MAX_TURN_STEPS
}

const fn default_checkpoint_stride() -> usize {
    CHECKPOINT_STRIDE
}

const fn default_session_state_debounce_ms() -> u64 {
    SESSION_STATE_DEBOUNCE_MS
}

const fn default_async_upgrade_threshold_ms() -> u64 {
    DEFAULT_ASYNC_UPGRADE_THRESHOLD_MS
}

const fn default_max_post_cancel_steps() -> usize {
    MAX_POST_CANCEL_STEPS
}

impl Default for AgentTunablesConfig {
    fn default() -> Self {
        Self {
            tool_timeout_secs: DEFAULT_TOOL_TIMEOUT_SECS,
            max_turn_steps: DEFAULT_MAX_TURN_STEPS,
            checkpoint_stride: CHECKPOINT_STRIDE,
            session_state_debounce_ms: SESSION_STATE_DEBOUNCE_MS,
            async_upgrade_threshold_ms: DEFAULT_ASYNC_UPGRADE_THRESHOLD_MS,
            max_post_cancel_steps: MAX_POST_CANCEL_STEPS,
        }
    }
}

impl AgentTunablesConfig {
    /// Returns the configured tool execution timeout as a [`std::time::Duration`].
    #[must_use]
    pub const fn tool_timeout(&self) -> std::time::Duration {
        std::time::Duration::from_secs(self.tool_timeout_secs)
    }

    /// Validates `[agent]` tunable bounds.
    ///
    /// # Errors
    /// Returns [`ConfigError::InvalidValue`] if `tool_timeout_secs == 0`, `max_turn_steps == 0`,
    /// or `checkpoint_stride == 0`.
    pub fn validate(&self) -> Result<(), ConfigError> {
        if self.tool_timeout_secs == 0 {
            return Err(ConfigError::InvalidValue {
                key: "agent.tool_timeout_secs".to_owned(),
                value: "0".to_owned(),
                expected: "a positive number of seconds".to_owned(),
            });
        }
        if self.max_turn_steps == 0 {
            return Err(ConfigError::InvalidValue {
                key: "agent.max_turn_steps".to_owned(),
                value: "0".to_owned(),
                expected: "at least 1 turn step".to_owned(),
            });
        }
        if self.checkpoint_stride == 0 {
            return Err(ConfigError::InvalidValue {
                key: "agent.checkpoint_stride".to_owned(),
                value: "0".to_owned(),
                expected: "a positive token stride".to_owned(),
            });
        }
        Ok(())
    }

    /// Records default provenance entries for `[agent]` tunables.
    pub fn record_defaults(provenance: &mut crate::provenance::ProvenanceTracker) {
        use crate::provenance::ConfigLayer;
        for key in [
            "agent.tool_timeout_secs",
            "agent.max_turn_steps",
            "agent.checkpoint_stride",
            "agent.session_state_debounce_ms",
            "agent.async_upgrade_threshold_ms",
            "agent.max_post_cancel_steps",
        ] {
            provenance.record(key, ConfigLayer::Default, None);
        }
    }

    /// Merges `[agent]` keys present in `agent_tab` into `self` and records provenance.
    pub fn merge_from_toml_table(
        &mut self,
        agent_tab: &toml::value::Table,
        parsed: &Self,
        provenance: &mut crate::provenance::ProvenanceTracker,
        layer: crate::provenance::ConfigLayer,
        source: &str,
    ) {
        if agent_tab.contains_key("tool_timeout_secs") || agent_tab.contains_key("tool_timeout") {
            self.tool_timeout_secs = parsed.tool_timeout_secs;
            provenance.record("agent.tool_timeout_secs", layer, Some(source));
        }
        if agent_tab.contains_key("max_turn_steps") {
            self.max_turn_steps = parsed.max_turn_steps;
            provenance.record("agent.max_turn_steps", layer, Some(source));
        }
        if agent_tab.contains_key("checkpoint_stride") {
            self.checkpoint_stride = parsed.checkpoint_stride;
            provenance.record("agent.checkpoint_stride", layer, Some(source));
        }
        if agent_tab.contains_key("session_state_debounce_ms") {
            self.session_state_debounce_ms = parsed.session_state_debounce_ms;
            provenance.record("agent.session_state_debounce_ms", layer, Some(source));
        }
        if agent_tab.contains_key("async_upgrade_threshold_ms") {
            self.async_upgrade_threshold_ms = parsed.async_upgrade_threshold_ms;
            provenance.record("agent.async_upgrade_threshold_ms", layer, Some(source));
        }
        if agent_tab.contains_key("max_post_cancel_steps") {
            self.max_post_cancel_steps = parsed.max_post_cancel_steps;
            provenance.record("agent.max_post_cancel_steps", layer, Some(source));
        }
    }
}

/// Dotted key of the trajectory compression age threshold in days.
pub const SESSION_COMPRESS_AFTER_DAYS_KEY: &str = "session.compress_after_days";
/// Dotted key of the trajectory compression mode.
pub const SESSION_COMPRESSION_MODE_KEY: &str = "session.compression_mode";
/// Dotted key of the conversation retention age limit in days (`0` = keep indefinitely).
pub const SESSION_RETENTION_DAYS_KEY: &str = "session.retention_days";
/// Dotted key of the maximum retained conversation count (`0` = unlimited).
pub const SESSION_MAX_RETAINED_CONVERSATIONS_KEY: &str = "session.max_retained_conversations";
/// Dotted key of the artifact cleanup policy.
pub const SESSION_ARTIFACT_CLEANUP_POLICY_KEY: &str = "session.artifact_cleanup_policy";
/// Dotted key of the artifact retention age limit in days (`0` = use `compress_after_days` or disabled).
pub const SESSION_ARTIFACT_RETENTION_DAYS_KEY: &str = "session.artifact_retention_days";
/// Dotted key of the maximum retained versions per artifact after compaction.
pub const SESSION_MAX_ARTIFACT_VERSIONS_KEY: &str = "session.max_artifact_versions";
/// Dotted key controlling whether orphaned attachment blobs are deleted during maintenance.
pub const SESSION_PRUNE_UNREFERENCED_ATTACHMENTS_KEY: &str =
    "session.prune_unreferenced_attachments";
/// Dotted key controlling whether bookmarked conversations are exempted from full deletion.
pub const SESSION_PRESERVE_BOOKMARKED_CONVERSATIONS_KEY: &str =
    "session.preserve_bookmarked_conversations";
/// Dotted key controlling the bounded batch size per transaction during trajectory maintenance.
pub const SESSION_MAINTENANCE_BATCH_SIZE_KEY: &str = "session.maintenance_batch_size";

/// Default inactive age in days before a conversation is compressed (`7` days).
pub const DEFAULT_COMPRESS_AFTER_DAYS: u32 = 7;
/// Default conversation retention window in days (`0` = keep indefinitely unless configured).
pub const DEFAULT_RETENTION_DAYS: u32 = 0;
/// Default cap on retained conversations (`0` = unlimited unless configured).
pub const DEFAULT_MAX_RETAINED_CONVERSATIONS: u32 = 0;
/// Default age in days before artifacts are completely removed when `remove_old_artifacts` is active (`0` = disabled / uses `compress_after_days`).
pub const DEFAULT_ARTIFACT_RETENTION_DAYS: u32 = 0;
/// Default number of recent artifact versions kept when pruning intermediate artifact history.
pub const DEFAULT_MAX_ARTIFACT_VERSIONS: u32 = 3;
/// Default bounded number of conversations processed per maintenance batch transaction.
pub const DEFAULT_MAINTENANCE_BATCH_SIZE: usize = 64;

/// Wire spelling of [`TrajectoryCompressionMode::Off`].
pub const COMPRESSION_MODE_OFF_STR: &str = "off";
/// Wire spelling of [`TrajectoryCompressionMode::CompactDeltasAndZlib`].
pub const COMPRESSION_MODE_COMPACT_DELTAS_AND_ZLIB_STR: &str = "compact_deltas_and_zlib";
/// Wire spelling of [`TrajectoryCompressionMode::Aggressive`].
pub const COMPRESSION_MODE_AGGRESSIVE_STR: &str = "aggressive";

/// Strategy used to compress older conversations and long trajectories.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize, Default,
)]
#[serde(rename_all = "snake_case")]
pub enum TrajectoryCompressionMode {
    /// Do not compress older conversations automatically.
    Off,
    /// Collapse append-only streaming event logs into the materialized tree snapshot, prune
    /// intermediate artifact versions, and seal the snapshot in a lossless `FLMZ` zlib envelope.
    #[default]
    CompactDeltasAndZlib,
    /// Everything in [`Self::CompactDeltasAndZlib`] plus pruning inactive dead-end branches and
    /// truncating bulky historical tool outputs / reasoning traces while preserving prompts and bookmarks.
    Aggressive,
}

impl TrajectoryCompressionMode {
    /// Canonical wire spelling used in `agent.toml`, CLI, and FFI.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Off => COMPRESSION_MODE_OFF_STR,
            Self::CompactDeltasAndZlib => COMPRESSION_MODE_COMPACT_DELTAS_AND_ZLIB_STR,
            Self::Aggressive => COMPRESSION_MODE_AGGRESSIVE_STR,
        }
    }

    /// All compression modes in escalating order.
    pub const ALL: [Self; 3] = [Self::Off, Self::CompactDeltasAndZlib, Self::Aggressive];

    /// Whether trajectory compression is enabled.
    #[must_use]
    pub const fn is_enabled(self) -> bool {
        !matches!(self, Self::Off)
    }

    /// Whether aggressive branch/payload pruning is enabled.
    #[must_use]
    pub const fn is_aggressive(self) -> bool {
        matches!(self, Self::Aggressive)
    }
}

impl fmt::Display for TrajectoryCompressionMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for TrajectoryCompressionMode {
    type Err = ConfigError;

    fn from_str(raw: &str) -> Result<Self, Self::Err> {
        Self::ALL
            .into_iter()
            .find(|mode| mode.as_str() == raw)
            .ok_or_else(|| ConfigError::InvalidValue {
                key: SESSION_COMPRESSION_MODE_KEY.to_owned(),
                value: raw.to_owned(),
                expected: format!("one of {}", Self::ALL.map(Self::as_str).join(", ")),
            })
    }
}

/// Wire spelling of [`ArtifactCleanupPolicy::KeepAll`].
pub const ARTIFACT_CLEANUP_KEEP_ALL_STR: &str = "keep_all";
/// Wire spelling of [`ArtifactCleanupPolicy::PruneOldVersions`].
pub const ARTIFACT_CLEANUP_PRUNE_OLD_VERSIONS_STR: &str = "prune_old_versions";
/// Wire spelling of [`ArtifactCleanupPolicy::RemoveOldArtifacts`].
pub const ARTIFACT_CLEANUP_REMOVE_OLD_ARTIFACTS_STR: &str = "remove_old_artifacts";

/// Policy governing how rich artifacts (`<flm-artifact>`) and version histories are cleaned up in older conversations.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize, Default,
)]
#[serde(rename_all = "snake_case")]
pub enum ArtifactCleanupPolicy {
    /// Keep every artifact and every historical version indefinitely.
    KeepAll,
    /// Retain only the active version plus up to `max_artifact_versions` latest versions on older conversations.
    #[default]
    PruneOldVersions,
    /// Completely remove all artifacts from conversations older than `artifact_retention_days` (or `compress_after_days`).
    RemoveOldArtifacts,
}

impl ArtifactCleanupPolicy {
    /// Canonical wire spelling used in `agent.toml`, CLI, and FFI.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::KeepAll => ARTIFACT_CLEANUP_KEEP_ALL_STR,
            Self::PruneOldVersions => ARTIFACT_CLEANUP_PRUNE_OLD_VERSIONS_STR,
            Self::RemoveOldArtifacts => ARTIFACT_CLEANUP_REMOVE_OLD_ARTIFACTS_STR,
        }
    }

    /// All artifact cleanup policies in escalating order.
    pub const ALL: [Self; 3] = [
        Self::KeepAll,
        Self::PruneOldVersions,
        Self::RemoveOldArtifacts,
    ];

    /// Returns `true` if this policy completely removes old artifacts.
    #[must_use]
    pub const fn removes_all_artifacts(self) -> bool {
        matches!(self, Self::RemoveOldArtifacts)
    }

    /// Returns `true` if this policy prunes historical versions.
    #[must_use]
    pub const fn prunes_versions(self) -> bool {
        matches!(self, Self::PruneOldVersions)
    }
}

impl fmt::Display for ArtifactCleanupPolicy {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for ArtifactCleanupPolicy {
    type Err = ConfigError;

    fn from_str(raw: &str) -> Result<Self, Self::Err> {
        Self::ALL
            .into_iter()
            .find(|policy| policy.as_str() == raw)
            .ok_or_else(|| ConfigError::InvalidValue {
                key: SESSION_ARTIFACT_CLEANUP_POLICY_KEY.to_owned(),
                value: raw.to_owned(),
                expected: format!("one of {}", Self::ALL.map(Self::as_str).join(", ")),
            })
    }
}

/// `[session]` table.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SessionConfig {
    /// Resume policy applied on the next app start.
    #[serde(default)]
    pub autoresume: AutoresumePolicy,
    /// In-flight turns older than this are marked interrupted instead of resumed.
    #[serde(default = "default_resume_max_age_secs")]
    pub resume_max_age_secs: u64,
    /// Token stride between durable generation checkpoints (`CHECKPOINT_STRIDE`, `L75.J.5`).
    #[serde(default = "default_checkpoint_stride")]
    pub checkpoint_stride: usize,
    /// UI session state persistence debounce interval in milliseconds (`SESSION_STATE_DEBOUNCE_MS`, `L75.J.5`).
    #[serde(default = "default_session_state_debounce_ms")]
    pub session_state_debounce_ms: u64,
    /// Compress conversations inactive for more than this many days (`0` = disabled).
    #[serde(default = "default_compress_after_days")]
    pub compress_after_days: u32,
    /// Compression mode applied to conversations older than `compress_after_days`.
    #[serde(default)]
    pub compression_mode: TrajectoryCompressionMode,
    /// Remove conversations and all associated artifacts/events older than this many days (`0` = keep indefinitely).
    #[serde(default = "default_retention_days")]
    pub retention_days: u32,
    /// Maximum number of conversations retained in the store (`0` = unlimited; oldest by `updated_at` evicted first).
    #[serde(default = "default_max_retained_conversations")]
    pub max_retained_conversations: u32,
    /// Cleanup policy for rich artifacts and version histories on older conversations.
    #[serde(default)]
    pub artifact_cleanup_policy: ArtifactCleanupPolicy,
    /// Age threshold in days after which artifacts are removed when `artifact_cleanup_policy = "remove_old_artifacts"`
    /// (`0` = falls back to `compress_after_days` when `RemoveOldArtifacts` is selected).
    #[serde(default = "default_artifact_retention_days")]
    pub artifact_retention_days: u32,
    /// Maximum number of recent versions kept per artifact when pruning version history (`>= 1`).
    #[serde(default = "default_max_artifact_versions")]
    pub max_artifact_versions: u32,
    /// Whether unreferenced content-addressed attachment blobs are garbage-collected during cleanup.
    #[serde(default = "default_true")]
    pub prune_unreferenced_attachments: bool,
    /// Whether conversations with active user/agent bookmarks are protected from complete deletion.
    #[serde(default = "default_true")]
    pub preserve_bookmarked_conversations: bool,
    /// Maximum number of conversations processed per bounded batch transaction during maintenance (`>= 1`).
    #[serde(default = "default_maintenance_batch_size")]
    pub maintenance_batch_size: usize,
    /// Default `LoRA` adapter seeded into newly created conversations (`[session].default_adapter` / `[session].adapter`, `L82.B`).
    #[serde(default, alias = "adapter", skip_serializing_if = "Option::is_none")]
    pub default_adapter: Option<AdapterIdentity>,
}

const fn default_resume_max_age_secs() -> u64 {
    DEFAULT_RESUME_MAX_AGE_SECS
}

const fn default_compress_after_days() -> u32 {
    DEFAULT_COMPRESS_AFTER_DAYS
}

const fn default_retention_days() -> u32 {
    DEFAULT_RETENTION_DAYS
}

const fn default_max_retained_conversations() -> u32 {
    DEFAULT_MAX_RETAINED_CONVERSATIONS
}

const fn default_artifact_retention_days() -> u32 {
    DEFAULT_ARTIFACT_RETENTION_DAYS
}

const fn default_max_artifact_versions() -> u32 {
    DEFAULT_MAX_ARTIFACT_VERSIONS
}

const fn default_true() -> bool {
    true
}

const fn default_maintenance_batch_size() -> usize {
    DEFAULT_MAINTENANCE_BATCH_SIZE
}

impl Default for SessionConfig {
    fn default() -> Self {
        Self {
            autoresume: AutoresumePolicy::default(),
            resume_max_age_secs: DEFAULT_RESUME_MAX_AGE_SECS,
            checkpoint_stride: CHECKPOINT_STRIDE,
            session_state_debounce_ms: SESSION_STATE_DEBOUNCE_MS,
            compress_after_days: DEFAULT_COMPRESS_AFTER_DAYS,
            compression_mode: TrajectoryCompressionMode::default(),
            retention_days: DEFAULT_RETENTION_DAYS,
            max_retained_conversations: DEFAULT_MAX_RETAINED_CONVERSATIONS,
            artifact_cleanup_policy: ArtifactCleanupPolicy::default(),
            artifact_retention_days: DEFAULT_ARTIFACT_RETENTION_DAYS,
            max_artifact_versions: DEFAULT_MAX_ARTIFACT_VERSIONS,
            prune_unreferenced_attachments: true,
            preserve_bookmarked_conversations: true,
            maintenance_batch_size: DEFAULT_MAINTENANCE_BATCH_SIZE,
            default_adapter: None,
        }
    }
}

impl SessionConfig {
    /// Rejects combinations that can never resume anything while claiming to, or invalid maintenance bounds.
    ///
    /// # Errors
    /// Returns [`ConfigError::InvalidValue`] when a resuming policy is paired with a zero age
    /// window, zero checkpoint stride, zero artifact versions, or zero maintenance batch size.
    pub fn validate(&self) -> Result<(), ConfigError> {
        if self.autoresume != AutoresumePolicy::Off && self.resume_max_age_secs == 0 {
            return Err(ConfigError::InvalidValue {
                key: SESSION_RESUME_MAX_AGE_KEY.to_owned(),
                value: self.resume_max_age_secs.to_string(),
                expected: format!(
                    "a positive number of seconds when {SESSION_AUTORESUME_KEY} is not `{AUTORESUME_OFF_STR}`"
                ),
            });
        }
        if self.checkpoint_stride == 0 {
            return Err(ConfigError::InvalidValue {
                key: "session.checkpoint_stride".to_owned(),
                value: "0".to_owned(),
                expected: "a positive token stride".to_owned(),
            });
        }
        if self.max_artifact_versions == 0 {
            return Err(ConfigError::InvalidValue {
                key: SESSION_MAX_ARTIFACT_VERSIONS_KEY.to_owned(),
                value: "0".to_owned(),
                expected: "at least 1 retained artifact version".to_owned(),
            });
        }
        if self.maintenance_batch_size == 0 {
            return Err(ConfigError::InvalidValue {
                key: SESSION_MAINTENANCE_BATCH_SIZE_KEY.to_owned(),
                value: "0".to_owned(),
                expected: "at least 1 conversation per maintenance batch".to_owned(),
            });
        }
        if self
            .default_adapter
            .as_ref()
            .is_some_and(AdapterIdentity::is_empty)
        {
            return Err(ConfigError::InvalidValue {
                key: SESSION_DEFAULT_ADAPTER_KEY.to_owned(),
                value: String::new(),
                expected: "a non-empty adapter identifier".to_owned(),
            });
        }
        Ok(())
    }

    /// Resolves the canonical conversation retention period in days (`L147.A.1`).
    ///
    /// `[session].retention_days` (`0` = never delete, default `90`) is the primary `SSoT`.
    /// `[storage].retention_days` is consulted only as a deprecated fallback when
    /// `[session].retention_days` was not explicitly configured (`!session_explicit` and
    /// `self.retention_days == DEFAULT_RETENTION_DAYS`).
    #[must_use]
    pub const fn resolve_retention_days(
        &self,
        storage_fallback: Option<u32>,
        session_explicit: bool,
    ) -> u32 {
        if session_explicit || self.retention_days != DEFAULT_RETENTION_DAYS {
            self.retention_days
        } else if let Some(days) = storage_fallback {
            days
        } else {
            self.retention_days
        }
    }

    /// Resolves the effective retention period in days when explicit provenance is unavailable.
    #[must_use]
    pub const fn effective_retention_days(&self, storage_fallback: Option<u32>) -> u32 {
        self.resolve_retention_days(storage_fallback, false)
    }

    /// Records default provenance entries for `[session]` settings.
    pub fn record_defaults(provenance: &mut crate::provenance::ProvenanceTracker) {
        use crate::provenance::ConfigLayer;
        for key in [
            SESSION_AUTORESUME_KEY,
            SESSION_RESUME_MAX_AGE_KEY,
            "session.checkpoint_stride",
            "session.session_state_debounce_ms",
            SESSION_COMPRESS_AFTER_DAYS_KEY,
            SESSION_COMPRESSION_MODE_KEY,
            SESSION_RETENTION_DAYS_KEY,
            SESSION_MAX_RETAINED_CONVERSATIONS_KEY,
            SESSION_ARTIFACT_CLEANUP_POLICY_KEY,
            SESSION_ARTIFACT_RETENTION_DAYS_KEY,
            SESSION_MAX_ARTIFACT_VERSIONS_KEY,
            SESSION_PRUNE_UNREFERENCED_ATTACHMENTS_KEY,
            SESSION_PRESERVE_BOOKMARKED_CONVERSATIONS_KEY,
            SESSION_MAINTENANCE_BATCH_SIZE_KEY,
            SESSION_DEFAULT_ADAPTER_KEY,
        ] {
            provenance.record(key, ConfigLayer::Default, None);
        }
    }

    /// Merges `[session]` keys present in `session_tab` into `self` and records provenance.
    pub fn merge_from_toml_table(
        &mut self,
        session_tab: &toml::value::Table,
        parsed: &Self,
        provenance: &mut crate::provenance::ProvenanceTracker,
        layer: crate::provenance::ConfigLayer,
        source: &str,
    ) {
        if session_tab.contains_key("autoresume") {
            self.autoresume = parsed.autoresume;
            provenance.record(SESSION_AUTORESUME_KEY, layer, Some(source));
        }
        if session_tab.contains_key("resume_max_age_secs") {
            self.resume_max_age_secs = parsed.resume_max_age_secs;
            provenance.record(SESSION_RESUME_MAX_AGE_KEY, layer, Some(source));
        }
        if session_tab.contains_key("checkpoint_stride") {
            self.checkpoint_stride = parsed.checkpoint_stride;
            provenance.record("session.checkpoint_stride", layer, Some(source));
        }
        if session_tab.contains_key("session_state_debounce_ms") {
            self.session_state_debounce_ms = parsed.session_state_debounce_ms;
            provenance.record("session.session_state_debounce_ms", layer, Some(source));
        }
        if session_tab.contains_key("compress_after_days") {
            self.compress_after_days = parsed.compress_after_days;
            provenance.record(SESSION_COMPRESS_AFTER_DAYS_KEY, layer, Some(source));
        }
        if session_tab.contains_key("compression_mode") {
            self.compression_mode = parsed.compression_mode;
            provenance.record(SESSION_COMPRESSION_MODE_KEY, layer, Some(source));
        }
        if session_tab.contains_key("retention_days") {
            self.retention_days = parsed.retention_days;
            provenance.record(SESSION_RETENTION_DAYS_KEY, layer, Some(source));
        }
        if session_tab.contains_key("max_retained_conversations") {
            self.max_retained_conversations = parsed.max_retained_conversations;
            provenance.record(SESSION_MAX_RETAINED_CONVERSATIONS_KEY, layer, Some(source));
        }
        if session_tab.contains_key("artifact_cleanup_policy") {
            self.artifact_cleanup_policy = parsed.artifact_cleanup_policy;
            provenance.record(SESSION_ARTIFACT_CLEANUP_POLICY_KEY, layer, Some(source));
        }
        if session_tab.contains_key("artifact_retention_days") {
            self.artifact_retention_days = parsed.artifact_retention_days;
            provenance.record(SESSION_ARTIFACT_RETENTION_DAYS_KEY, layer, Some(source));
        }
        if session_tab.contains_key("max_artifact_versions") {
            self.max_artifact_versions = parsed.max_artifact_versions;
            provenance.record(SESSION_MAX_ARTIFACT_VERSIONS_KEY, layer, Some(source));
        }
        if session_tab.contains_key("prune_unreferenced_attachments") {
            self.prune_unreferenced_attachments = parsed.prune_unreferenced_attachments;
            provenance.record(
                SESSION_PRUNE_UNREFERENCED_ATTACHMENTS_KEY,
                layer,
                Some(source),
            );
        }
        if session_tab.contains_key("preserve_bookmarked_conversations") {
            self.preserve_bookmarked_conversations = parsed.preserve_bookmarked_conversations;
            provenance.record(
                SESSION_PRESERVE_BOOKMARKED_CONVERSATIONS_KEY,
                layer,
                Some(source),
            );
        }
        if session_tab.contains_key("maintenance_batch_size") {
            self.maintenance_batch_size = parsed.maintenance_batch_size;
            provenance.record(SESSION_MAINTENANCE_BATCH_SIZE_KEY, layer, Some(source));
        }
        if session_tab.contains_key("default_adapter") || session_tab.contains_key("adapter") {
            self.default_adapter.clone_from(&parsed.default_adapter);
            provenance.record(SESSION_DEFAULT_ADAPTER_KEY, layer, Some(source));
        }
    }

    /// Returns the default adapter identifier string if configured (`L82.B`).
    #[must_use]
    pub fn default_adapter_id(&self) -> Option<&str> {
        self.default_adapter.as_ref().map(AdapterIdentity::as_str)
    }

    /// Sets the default adapter identifier (`L82.B`).
    #[must_use]
    pub fn with_default_adapter(mut self, adapter: impl Into<AdapterIdentity>) -> Self {
        self.default_adapter = Some(adapter.into());
        self
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wire_names_round_trip_through_serde_and_from_str() {
        for policy in AutoresumePolicy::ALL {
            let toml_text = toml::to_string(&SessionConfig {
                autoresume: policy,
                resume_max_age_secs: 1,
                ..SessionConfig::default()
            })
            .expect("serialize");
            assert!(toml_text.contains(&format!("autoresume = \"{}\"", policy.as_str())));
            let parsed: SessionConfig = toml::from_str(&toml_text).expect("parse");
            assert_eq!(parsed.autoresume, policy);
            assert_eq!(
                policy.as_str().parse::<AutoresumePolicy>().expect("parse"),
                policy
            );
        }
    }

    #[test]
    fn unknown_policy_fails_loudly() {
        let outcome = "resume_everything".parse::<AutoresumePolicy>();
        assert!(matches!(
            outcome,
            Err(ConfigError::InvalidValue { key, .. }) if key == SESSION_AUTORESUME_KEY
        ));
        let toml_err = toml::from_str::<SessionConfig>("autoresume = \"resume_everything\"");
        assert!(toml_err.is_err_and(|err| err.to_string().contains("resume_everything")));
    }

    #[test]
    fn platform_defaults_follow_the_design() {
        assert_eq!(
            AutoresumePolicy::platform_default(HostPlatformClass::Desktop),
            AutoresumePolicy::ContinueOutput
        );
        assert_eq!(
            AutoresumePolicy::platform_default(HostPlatformClass::Mobile),
            AutoresumePolicy::ResumePrompt
        );
        assert_eq!(
            AutoresumePolicy::platform_default(HostPlatformClass::Web),
            AutoresumePolicy::ResumePrompt
        );
        assert_eq!(
            SessionConfig::default().autoresume,
            AutoresumePolicy::platform_default(HostPlatformClass::current())
        );
        assert_eq!(
            SessionConfig::default().resume_max_age_secs,
            DEFAULT_RESUME_MAX_AGE_SECS
        );
    }

    #[test]
    fn ladder_order_and_turn_regeneration() {
        assert!(AutoresumePolicy::Off < AutoresumePolicy::RestoreView);
        assert!(AutoresumePolicy::RestoreView < AutoresumePolicy::ResumePrompt);
        assert!(AutoresumePolicy::ResumePrompt < AutoresumePolicy::ContinueOutput);
        assert!(!AutoresumePolicy::Off.regenerates_turn());
        assert!(!AutoresumePolicy::RestoreView.regenerates_turn());
        assert!(AutoresumePolicy::ResumePrompt.regenerates_turn());
        assert!(AutoresumePolicy::ContinueOutput.regenerates_turn());
    }

    #[test]
    fn zero_age_window_with_resuming_policy_is_rejected() {
        let bad = SessionConfig {
            autoresume: AutoresumePolicy::ResumePrompt,
            resume_max_age_secs: 0,
            ..SessionConfig::default()
        };
        assert!(matches!(
            bad.validate(),
            Err(ConfigError::InvalidValue { key, .. }) if key == SESSION_RESUME_MAX_AGE_KEY
        ));
        SessionConfig {
            autoresume: AutoresumePolicy::Off,
            resume_max_age_secs: 0,
            ..SessionConfig::default()
        }
        .validate()
        .expect("off policy ignores the window");
    }

    #[test]
    fn default_adapter_parsing_and_validation() {
        let toml_src = "default_adapter = \"lora-sql-v1\"\n";
        let parsed: SessionConfig = toml::from_str(toml_src).expect("parse compact string");
        assert_eq!(
            parsed.default_adapter,
            Some(AdapterIdentity::new("lora-sql-v1"))
        );
        assert_eq!(parsed.default_adapter_id(), Some("lora-sql-v1"));
        parsed.validate().expect("valid adapter");

        let bad_adapter = SessionConfig {
            default_adapter: Some(AdapterIdentity::new("")),
            ..SessionConfig::default()
        };
        assert!(matches!(
            bad_adapter.validate(),
            Err(ConfigError::InvalidValue { key, .. }) if key == SESSION_DEFAULT_ADAPTER_KEY
        ));

        let builder = SessionConfig::default().with_default_adapter("lora-builder-seed");
        assert_eq!(builder.default_adapter_id(), Some("lora-builder-seed"));
    }
}
