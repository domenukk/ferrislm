#![forbid(unsafe_code)]
//! Non-blocking `notify_user` tool (`NotifyUserTool`), `UserNotice` taxonomy, and [`UserNoticeBroker`] (`L107.A.1`).

use std::sync::{
    Arc, Mutex,
    atomic::{AtomicU64, Ordering},
};

use serde::{Deserialize, Serialize};

use crate::{
    permission::Permission,
    prompts::render_tool_notify_user_description,
    tool::{Tool, ToolError, ToolFuture, ToolSpec},
};

/// Canonical tool name for non-blocking user notices (`L107.A.1`).
pub const TOOL_NAME_NOTIFY_USER: &str = "notify_user";

/// Default deduplication window in milliseconds for coalescing `ToastPill` notices (`L107.A.1`).
pub const DEFAULT_NOTICE_DEDUP_WINDOW_MS: u64 = 3_000;

/// Severity level for structured user notices (`L107.A.1`).
#[derive(
    Debug,
    Clone,
    Copy,
    Default,
    PartialEq,
    Eq,
    PartialOrd,
    Ord,
    Hash,
    Serialize,
    Deserialize,
    schemars::JsonSchema,
)]
#[serde(rename_all = "snake_case")]
pub enum NoticeSeverity {
    /// Informational milestone or status update.
    #[default]
    Info,
    /// Successful background operation or confirmation.
    Success,
    /// Non-fatal degradation, retry, or caution notice.
    Warning,
    /// Actionable error condition.
    Error,
}

impl NoticeSeverity {
    /// Returns the static `snake_case` identifier for this severity.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Info => "info",
            Self::Success => "success",
            Self::Warning => "warning",
            Self::Error => "error",
        }
    }
}

impl std::fmt::Display for NoticeSeverity {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Deterministic UI placement slot for a [`UserNotice`] (`L107.A.1`).
#[derive(
    Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize, schemars::JsonSchema,
)]
#[serde(rename_all = "snake_case")]
pub enum NoticePlacement {
    /// Attached inline to the active turn/tool card in the transcript (`Slot 1`).
    #[default]
    InlineTurn,
    /// Routed to the single coalesced toast pill with `(×N)` deduplication (`Slot 3`).
    ToastPill,
    /// Routed to the single 36px top system health strip (`Slot 4`).
    SystemBanner,
}

impl NoticePlacement {
    /// Returns the static `snake_case` identifier for this placement slot.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::InlineTurn => "inline_turn",
            Self::ToastPill => "toast_pill",
            Self::SystemBanner => "system_banner",
        }
    }
}

impl std::fmt::Display for NoticePlacement {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Priority ordering for [`NoticePlacement::SystemBanner`] conditions (`L107.A.1`).
///
/// Ranks `ActionRequiredInOtherChat > StorageOrConfigDegraded > HardwareFallback > UpdateAvailable`.
#[derive(
    Debug,
    Clone,
    Copy,
    PartialEq,
    Eq,
    PartialOrd,
    Ord,
    Hash,
    Serialize,
    Deserialize,
    schemars::JsonSchema,
)]
#[serde(rename_all = "snake_case")]
pub enum SystemBannerPriority {
    /// Application or model update available (`lowest priority`).
    UpdateAvailable = 1,
    /// GPU/NPU fallback or VRAM budget pressure warning.
    HardwareFallback = 2,
    /// Corrupt config `.bak` recovery or `Redb` read-only fallback.
    StorageOrConfigDegraded = 3,
    /// Another background conversation is blocked awaiting a user approval or question (`highest priority`).
    ActionRequiredInOtherChat = 4,
}

impl SystemBannerPriority {
    /// Returns the numeric priority rank (`4` highest, `1` lowest).
    #[must_use]
    pub const fn rank(self) -> u8 {
        self as u8
    }

    /// Returns the static `snake_case` identifier for this banner priority.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ActionRequiredInOtherChat => "action_required_in_other_chat",
            Self::StorageOrConfigDegraded => "storage_or_config_degraded",
            Self::HardwareFallback => "hardware_fallback",
            Self::UpdateAvailable => "update_available",
        }
    }
}

/// Structured user-facing notice emitted via `ChatEvent::UserNotice` (`L107.A.1`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct UserNotice {
    /// Unique notice identifier (`ntc_0001`).
    pub id: String,
    /// Severity level (`Info`, `Success`, `Warning`, `Error`).
    pub severity: NoticeSeverity,
    /// Target UI surface slot (`InlineTurn`, `ToastPill`, `SystemBanner`).
    pub placement: NoticePlacement,
    /// Stable deduplication key (e.g. `"mcp.reconnect.github"`, `"download.retry.429"`, `"clipboard.copy"`).
    pub dedup_key: String,
    /// Short human-readable headline.
    pub title: String,
    /// Optional extended diagnostic detail.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub detail: Option<String>,
    /// Coalesced occurrence count (`1` on first emission, incremented on duplicate `dedup_key`).
    pub occurrence_count: u32,
    /// Monotonic/wall-clock emission timestamp in milliseconds.
    pub timestamp_ms: u64,
    /// Optional priority when `placement == NoticePlacement::SystemBanner`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub banner_priority: Option<SystemBannerPriority>,
}

impl UserNotice {
    /// Formats the title with an in-place `(×N)` multiplier suffix when `occurrence_count > 1`.
    #[must_use]
    pub fn formatted_badge_title(&self) -> String {
        if self.occurrence_count > 1 {
            format!("{} (×{})", self.title, self.occurrence_count)
        } else {
            self.title.clone()
        }
    }
}

/// Arguments accepted by the `notify_user` tool (`L107.A.1`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct NotifyUserArgs {
    /// Short human-readable notice headline.
    pub title: String,
    /// Optional extended detail or diagnostic message.
    #[serde(default)]
    pub detail: Option<String>,
    /// Notice severity (`info`, `success`, `warning`, `error`).
    #[serde(default)]
    pub severity: NoticeSeverity,
    /// Surface placement (`inline_turn`, `toast_pill`, `system_banner`).
    #[serde(default)]
    pub placement: NoticePlacement,
    /// Optional deduplication key for coalescing repeated notices within 3,000 ms.
    #[serde(default)]
    pub dedup_key: Option<String>,
}

const NOTICE_BROADCAST_CAPACITY: usize = 64;

/// Broker recording and broadcasting [`UserNotice`] emissions from [`NotifyUserTool`] (`L107.A.1`).
#[derive(Clone)]
pub struct UserNoticeBroker {
    history: Arc<Mutex<Vec<UserNotice>>>,
    notice_tx: tokio::sync::broadcast::Sender<UserNotice>,
    seq: Arc<AtomicU64>,
}

impl Default for UserNoticeBroker {
    fn default() -> Self {
        let (notice_tx, _rx) = tokio::sync::broadcast::channel(NOTICE_BROADCAST_CAPACITY);
        Self {
            history: Arc::new(Mutex::new(Vec::new())),
            notice_tx,
            seq: Arc::new(AtomicU64::new(0)),
        }
    }
}

impl std::fmt::Debug for UserNoticeBroker {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let count = self.emitted_notices().len();
        f.debug_struct("UserNoticeBroker")
            .field("emitted_count", &count)
            .finish()
    }
}

impl UserNoticeBroker {
    /// Creates a new [`UserNoticeBroker`].
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Subscribes to newly emitted [`UserNotice`] payloads.
    #[must_use]
    pub fn subscribe_notices(&self) -> tokio::sync::broadcast::Receiver<UserNotice> {
        self.notice_tx.subscribe()
    }

    /// Allocates the next monotonic notice ID (`ntc_0001`) and emits a [`UserNotice`].
    #[must_use]
    pub fn emit_from_args(&self, args: NotifyUserArgs) -> UserNotice {
        let seq = self.seq.fetch_add(1, Ordering::SeqCst).saturating_add(1);
        let id = format!("ntc_{seq:04}");
        let dedup_key = args
            .dedup_key
            .filter(|k| !k.trim().is_empty())
            .unwrap_or_else(|| {
                format!(
                    "agent.notice.{}.{}",
                    args.severity.as_str(),
                    args.title.trim().to_ascii_lowercase().replace(' ', "_")
                )
            });
        let now_ms = crate::tools::schedule::UnixTimestampMs::now().as_u64();
        let notice = UserNotice {
            id,
            severity: args.severity,
            placement: args.placement,
            dedup_key,
            title: args.title,
            detail: args.detail,
            occurrence_count: 1,
            timestamp_ms: now_ms,
            banner_priority: None,
        };
        self.record_and_broadcast(notice)
    }

    /// Records `notice` in history and broadcasts it to subscribers.
    #[must_use]
    pub fn record_and_broadcast(&self, notice: UserNotice) -> UserNotice {
        {
            let mut guard = match self.history.lock() {
                Ok(g) => g,
                Err(p) => p.into_inner(),
            };
            guard.push(notice.clone());
        }
        if let Err(err) = self.notice_tx.send(notice.clone()) {
            tracing::debug!(error = %err, "No active subscribers on notify_user broadcast channel");
        }
        notice
    }

    /// Returns all notices emitted through this broker so far.
    #[must_use]
    pub fn emitted_notices(&self) -> Vec<UserNotice> {
        let guard = match self.history.lock() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        };
        guard.clone()
    }
}

/// Built-in `notify_user` tool allowing agents and background hooks to emit non-blocking [`UserNotice`] events (`L107.A.1`).
#[derive(Debug, Clone)]
pub struct NotifyUserTool {
    spec: ToolSpec,
    broker: UserNoticeBroker,
}

impl Default for NotifyUserTool {
    fn default() -> Self {
        Self::new(UserNoticeBroker::new())
    }
}

impl NotifyUserTool {
    /// Creates a new [`NotifyUserTool`] connected to `broker`.
    #[must_use]
    pub fn new(broker: UserNoticeBroker) -> Self {
        let spec = ToolSpec::for_rust_tool::<Self>(render_tool_notify_user_description());
        Self { spec, broker }
    }

    /// Returns a reference to the underlying [`UserNoticeBroker`].
    #[must_use]
    pub const fn broker(&self) -> &UserNoticeBroker {
        &self.broker
    }
}

crate::impl_rust_tool_for!(
    NotifyUserTool,
    NotifyUserArgs,
    TOOL_NAME_NOTIFY_USER,
    "Emit a non-blocking status, warning, or error notice to the user.",
    render_tool_notify_user_description
);

impl Tool for NotifyUserTool {
    fn spec(&self) -> &ToolSpec {
        &self.spec
    }

    fn permission(&self) -> Permission {
        Permission::Pure
    }

    fn execute<'a>(&'a self, args: &'a serde_json::Value) -> ToolFuture<'a> {
        Box::pin(async move {
            self.spec.validate_args(args)?;
            let parsed_args =
                NotifyUserArgs::deserialize(args).map_err(|err| ToolError::InvalidArgs {
                    name: self.name().clone(),
                    reason: format!("invalid notify_user arguments: {err}"),
                })?;

            if parsed_args.title.trim().is_empty() {
                return Err(ToolError::InvalidArgs {
                    name: self.name().clone(),
                    reason: "title cannot be empty".to_owned(),
                });
            }

            let notice = self.broker.emit_from_args(parsed_args);
            serde_json::to_value(&notice).map_err(|err| ToolError::ExecutionFailed {
                name: self.name().clone(),
                message: format!("failed serializing UserNotice: {err}"),
            })
        })
    }
}
