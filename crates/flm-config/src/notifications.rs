#![forbid(unsafe_code)]
//! App-wide and OS system notification configuration (`[notifications]`, Track `L95.D.1`).

use serde::{Deserialize, Serialize};

/// Default value for `notify_on_decision_required` (`true`).
pub const DEFAULT_NOTIFY_ON_DECISION_REQUIRED: bool = true;

/// Default value for `notify_on_background_turn_complete` (`true`).
pub const DEFAULT_NOTIFY_ON_BACKGROUND_TURN_COMPLETE: bool = true;

/// Default minimum background turn duration in seconds before firing an OS notification (`10` seconds).
pub const DEFAULT_MIN_BACKGROUND_DURATION_SECS: u64 = 10;

/// Default value for `redact_preview_in_os_notifications` (`false`).
pub const DEFAULT_REDACT_PREVIEW_IN_OS_NOTIFICATIONS: bool = false;

/// Default value for `in_app_decision_banners` (`true`).
pub const DEFAULT_IN_APP_DECISION_BANNERS: bool = true;

/// Default value for `in_app_completion_banners` (`true`).
pub const DEFAULT_IN_APP_COMPLETION_BANNERS: bool = true;

/// Default value for `os_notifications_on_decision` (`true`).
pub const DEFAULT_OS_NOTIFICATIONS_ON_DECISION: bool = true;

/// Default value for `os_notifications_on_completion` (`false`).
pub const DEFAULT_OS_NOTIFICATIONS_ON_COMPLETION: bool = false;

/// Default value for `cli_terminal_bell_on_decision` (`true`).
pub const DEFAULT_CLI_TERMINAL_BELL_ON_DECISION: bool = true;

const fn default_notify_on_decision_required() -> bool {
    DEFAULT_NOTIFY_ON_DECISION_REQUIRED
}

const fn default_notify_on_background_turn_complete() -> bool {
    DEFAULT_NOTIFY_ON_BACKGROUND_TURN_COMPLETE
}

const fn default_min_background_duration_secs() -> u64 {
    DEFAULT_MIN_BACKGROUND_DURATION_SECS
}

const fn default_redact_preview_in_os_notifications() -> bool {
    DEFAULT_REDACT_PREVIEW_IN_OS_NOTIFICATIONS
}

const fn default_in_app_decision_banners() -> bool {
    DEFAULT_IN_APP_DECISION_BANNERS
}

const fn default_in_app_completion_banners() -> bool {
    DEFAULT_IN_APP_COMPLETION_BANNERS
}

const fn default_os_notifications_on_decision() -> bool {
    DEFAULT_OS_NOTIFICATIONS_ON_DECISION
}

const fn default_os_notifications_on_completion() -> bool {
    DEFAULT_OS_NOTIFICATIONS_ON_COMPLETION
}

const fn default_cli_terminal_bell_on_decision() -> bool {
    DEFAULT_CLI_TERMINAL_BELL_ON_DECISION
}

/// App-wide attention banner and native OS system notification settings (`[notifications]`, `L95.D.1`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NotificationConfig {
    /// Emit an app-wide banner and OS notification whenever an unfocused conversation requires a user decision (`ask_question`, `ToolApproval`, `SubagentEscalation`, `PlanApproval`).
    #[serde(default = "default_notify_on_decision_required")]
    pub notify_on_decision_required: bool,
    /// Emit an OS notification when a background conversation completes a turn while unfocused.
    #[serde(default = "default_notify_on_background_turn_complete")]
    pub notify_on_background_turn_complete: bool,
    /// Minimum duration (in seconds) of a background turn before an OS completion notification is dispatched.
    #[serde(default = "default_min_background_duration_secs")]
    pub min_background_duration_secs: u64,
    /// Redact conversation titles and message previews in OS notification payloads even outside `anonymous_mode`.
    #[serde(default = "default_redact_preview_in_os_notifications")]
    pub redact_preview_in_os_notifications: bool,
    /// Enable in-app banner alerts when an unfocused conversation blocks on a decision.
    #[serde(default = "default_in_app_decision_banners")]
    pub in_app_decision_banners: bool,
    /// Enable in-app banner alerts when an unfocused conversation finishes a background turn.
    #[serde(default = "default_in_app_completion_banners")]
    pub in_app_completion_banners: bool,
    /// Enable OS-level desktop/mobile notifications when a conversation blocks on a decision.
    #[serde(default = "default_os_notifications_on_decision")]
    pub os_notifications_on_decision: bool,
    /// Enable OS-level desktop/mobile notifications when a background conversation completes.
    #[serde(default = "default_os_notifications_on_completion")]
    pub os_notifications_on_completion: bool,
    /// Emit OSC 9 / BEL terminal notifications in the CLI when a background decision arrives.
    #[serde(default = "default_cli_terminal_bell_on_decision")]
    pub cli_terminal_bell_on_decision: bool,
}

impl Default for NotificationConfig {
    fn default() -> Self {
        Self {
            notify_on_decision_required: DEFAULT_NOTIFY_ON_DECISION_REQUIRED,
            notify_on_background_turn_complete: DEFAULT_NOTIFY_ON_BACKGROUND_TURN_COMPLETE,
            min_background_duration_secs: DEFAULT_MIN_BACKGROUND_DURATION_SECS,
            redact_preview_in_os_notifications: DEFAULT_REDACT_PREVIEW_IN_OS_NOTIFICATIONS,
            in_app_decision_banners: DEFAULT_IN_APP_DECISION_BANNERS,
            in_app_completion_banners: DEFAULT_IN_APP_COMPLETION_BANNERS,
            os_notifications_on_decision: DEFAULT_OS_NOTIFICATIONS_ON_DECISION,
            os_notifications_on_completion: DEFAULT_OS_NOTIFICATIONS_ON_COMPLETION,
            cli_terminal_bell_on_decision: DEFAULT_CLI_TERMINAL_BELL_ON_DECISION,
        }
    }
}

impl NotificationConfig {
    /// Returns `true` if all fields match [`NotificationConfig::default`].
    #[must_use]
    pub fn is_default(&self) -> bool {
        *self == Self::default()
    }
}
