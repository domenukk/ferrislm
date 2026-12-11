#![forbid(unsafe_code)]
//! App-wide Decision & Attention Hub and cross-platform OS notification sink (`Track L95.D.1`).

use std::{
    fmt,
    sync::{
        Arc, Mutex, RwLock,
        atomic::{AtomicBool, Ordering},
    },
};

use flm_config::NotificationConfig;
use serde::{Deserialize, Serialize};

use crate::{
    overview::{PendingDecisionKind, current_timestamp_millis},
    types::{ConversationId, ConversationSummary},
};

/// Redacted OS notification title used when `anonymous_mode` or `redact_preview_in_os_notifications` is active.
pub const REDACTED_DECISION_OS_TITLE: &str = "Action required in ferrisLM";
/// Redacted OS notification body used when `anonymous_mode` or `redact_preview_in_os_notifications` is active.
pub const REDACTED_DECISION_OS_BODY: &str = "A conversation is waiting for your decision.";
/// Redacted OS notification title for background completion when redaction is active.
pub const REDACTED_COMPLETION_OS_TITLE: &str = "Reply ready in ferrisLM";
/// Redacted OS notification body for background completion when redaction is active.
pub const REDACTED_COMPLETION_OS_BODY: &str = "A background conversation finished its turn.";

/// Classification of an app-wide attention alert (`L95.D.1`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "alert_kind", rename_all = "snake_case")]
pub enum AttentionAlertKind {
    /// Unfocused conversation paused awaiting a human decision (`ask_question`, tool approval, etc.).
    DecisionRequired {
        /// Blocking decision details.
        decision: PendingDecisionKind,
    },
    /// Unfocused conversation completed a background turn.
    BackgroundTurnCompleted {
        /// Cumulative unread completed turn count on this conversation.
        unread_turn_count: u32,
        /// Turn execution duration in seconds.
        duration_secs: u64,
    },
    /// Unfocused conversation terminated with an error.
    BackgroundTurnFailed {
        /// Concise error preview.
        error_preview: String,
    },
}

/// App-wide attention alert emitted on the `ChatEvent` bus and tracked by [`DecisionAndAttentionHub`] (`L95.D.1`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AttentionAlert {
    /// Unique alert identifier.
    pub alert_id: String,
    /// Target conversation identifier.
    pub conversation_id: ConversationId,
    /// Conversation title at the time of alert generation.
    pub conversation_title: String,
    /// Alert classification and payload.
    pub kind: AttentionAlertKind,
    /// Human-readable single-line preview.
    pub preview: String,
    /// UTC timestamp in milliseconds when the alert fired.
    pub timestamp_ms: u64,
}

/// Sanitized payload sent to the host OS notification center or terminal OSC 9 sink (`L95.D.1`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OsNotificationPayload {
    /// Notification title (`REDACTED_*` when privacy redaction is active).
    pub title: String,
    /// Notification body (`REDACTED_*` when privacy redaction is active).
    pub body: String,
    /// Deep-link URI (`flm://conversation/<id>`) that focuses the target conversation on click.
    pub deep_link_uri: String,
    /// Target conversation identifier.
    pub conversation_id: ConversationId,
    /// Whether `title` and `body` were redacted for privacy (`anonymous_mode` or `redact_preview_in_os_notifications`).
    pub is_redacted: bool,
}

/// Cross-platform abstraction for dispatching OS-level or terminal notifications (`L95.D.1`).
pub trait HostNotificationSink: Send + Sync + fmt::Debug {
    /// Dispatches an OS or terminal notification payload.
    ///
    /// # Errors
    /// Returns a human-readable error message if the underlying host notification transport fails.
    fn notify_os(&self, payload: &OsNotificationPayload) -> Result<(), String>;
}

/// In-memory notification sink for deterministic testing and headless inspection (`L95.D.1`).
#[derive(Debug, Default)]
pub struct InMemoryNotificationSink {
    dispatched: Mutex<Vec<OsNotificationPayload>>,
}

impl InMemoryNotificationSink {
    /// Creates a new empty [`InMemoryNotificationSink`].
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns a snapshot of all notifications dispatched so far.
    #[must_use]
    pub fn dispatched_notifications(&self) -> Vec<OsNotificationPayload> {
        match self.dispatched.lock() {
            Ok(guard) => guard.clone(),
            Err(poisoned) => poisoned.into_inner().clone(),
        }
    }

    /// Clears the recorded notifications.
    pub fn clear(&self) {
        let mut guard = match self.dispatched.lock() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        };
        guard.clear();
    }
}

impl HostNotificationSink for InMemoryNotificationSink {
    fn notify_os(&self, payload: &OsNotificationPayload) -> Result<(), String> {
        let mut guard = match self.dispatched.lock() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        };
        guard.push(payload.clone());
        drop(guard);
        Ok(())
    }
}

/// Terminal OSC 9 + BEL notification sink for CLI sessions (`L95.D.1`).
#[derive(Debug, Default)]
pub struct CliOscNotificationSink {
    rendered_sequences: Mutex<Vec<String>>,
    emit_bel: AtomicBool,
}

impl CliOscNotificationSink {
    /// Creates a new [`CliOscNotificationSink`] with optional terminal bell (`\x07`).
    #[must_use]
    pub const fn new(emit_bel: bool) -> Self {
        Self {
            rendered_sequences: Mutex::new(Vec::new()),
            emit_bel: AtomicBool::new(emit_bel),
        }
    }

    /// Formats an OSC 9 desktop notification escape sequence (`\x1b]9;title: body\x07`).
    #[must_use]
    pub fn format_osc9_sequence(payload: &OsNotificationPayload, include_bel: bool) -> String {
        let sanitized_title = payload.title.replace(['\x1b', '\x07'], "");
        let sanitized_body = payload.body.replace(['\x1b', '\x07'], "");
        if include_bel {
            format!("\x1b]9;{sanitized_title}: {sanitized_body}\x07\x07")
        } else {
            format!("\x1b]9;{sanitized_title}: {sanitized_body}\x07")
        }
    }

    /// Returns all formatted OSC 9 escape sequences emitted so far.
    #[must_use]
    pub fn emitted_sequences(&self) -> Vec<String> {
        match self.rendered_sequences.lock() {
            Ok(guard) => guard.clone(),
            Err(poisoned) => poisoned.into_inner().clone(),
        }
    }
}

impl HostNotificationSink for CliOscNotificationSink {
    fn notify_os(&self, payload: &OsNotificationPayload) -> Result<(), String> {
        let seq = Self::format_osc9_sequence(payload, self.emit_bel.load(Ordering::Relaxed));
        let mut guard = match self.rendered_sequences.lock() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        };
        guard.push(seq);
        drop(guard);
        Ok(())
    }
}

/// Rust-owned coordinator for in-app attention banners and OS system notifications (`L95.D.1`).
#[derive(Debug)]
pub struct DecisionAndAttentionHub {
    config: RwLock<NotificationConfig>,
    anonymous_mode: AtomicBool,
    sink: Arc<dyn HostNotificationSink>,
    active_alerts: Mutex<Vec<AttentionAlert>>,
}

impl Default for DecisionAndAttentionHub {
    fn default() -> Self {
        Self::new(
            NotificationConfig::default(),
            false,
            Arc::new(InMemoryNotificationSink::new()),
        )
    }
}

impl DecisionAndAttentionHub {
    /// Creates a new [`DecisionAndAttentionHub`] with the given [`NotificationConfig`], privacy mode, and sink.
    #[must_use]
    pub fn new(
        config: NotificationConfig,
        anonymous_mode: bool,
        sink: Arc<dyn HostNotificationSink>,
    ) -> Self {
        Self {
            config: RwLock::new(config),
            anonymous_mode: AtomicBool::new(anonymous_mode),
            sink,
            active_alerts: Mutex::new(Vec::new()),
        }
    }

    /// Updates the active [`NotificationConfig`].
    pub fn update_config(&self, config: NotificationConfig) {
        let mut guard = match self.config.write() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        };
        *guard = config;
    }

    /// Returns the current [`NotificationConfig`].
    #[must_use]
    pub fn config(&self) -> NotificationConfig {
        match self.config.read() {
            Ok(g) => g.clone(),
            Err(p) => p.into_inner().clone(),
        }
    }

    /// Sets `anonymous_mode` (`true` forces OS notification redaction).
    pub fn set_anonymous_mode(&self, anonymous: bool) {
        self.anonymous_mode.store(anonymous, Ordering::Relaxed);
    }

    /// Returns all currently active (undismissed) in-app attention alerts.
    #[must_use]
    pub fn active_alerts(&self) -> Vec<AttentionAlert> {
        match self.active_alerts.lock() {
            Ok(g) => g.clone(),
            Err(p) => p.into_inner().clone(),
        }
    }

    /// Dismisses all active alerts associated with `conv_id` (e.g. when the user focuses or answers `conv_id`).
    pub fn dismiss_for_conversation(&self, conv_id: &ConversationId) {
        let mut guard = match self.active_alerts.lock() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        };
        guard.retain(|alert| &alert.conversation_id != conv_id);
    }

    /// Evaluates a new human-decision block on `summary`.
    /// When `is_focused` is `false` and decision alerts are enabled, records an [`AttentionAlert`]
    /// and dispatches an [`OsNotificationPayload`] through the configured [`HostNotificationSink`].
    pub fn on_decision_required(
        &self,
        summary: &ConversationSummary,
        decision: &PendingDecisionKind,
        is_focused: bool,
    ) -> Option<AttentionAlert> {
        let cfg = self.config();
        if !cfg.notify_on_decision_required {
            return None;
        }
        let now_ms = current_timestamp_millis();
        let preview = decision.summary_text();
        let alert = AttentionAlert {
            alert_id: format!(
                "alert-dec-{}-{}",
                summary.id.as_str(),
                decision.decision_id()
            ),
            conversation_id: summary.id.clone(),
            conversation_title: summary.title.clone(),
            kind: AttentionAlertKind::DecisionRequired {
                decision: decision.clone(),
            },
            preview: preview.clone(),
            timestamp_ms: now_ms,
        };

        if !is_focused && cfg.in_app_decision_banners {
            let mut guard = match self.active_alerts.lock() {
                Ok(g) => g,
                Err(p) => p.into_inner(),
            };
            guard.retain(|existing| existing.alert_id != alert.alert_id);
            guard.push(alert.clone());
        }

        if !is_focused && cfg.os_notifications_on_decision {
            let redact = self.anonymous_mode.load(Ordering::Relaxed)
                || cfg.redact_preview_in_os_notifications;
            let (title, body) = if redact {
                (
                    REDACTED_DECISION_OS_TITLE.to_owned(),
                    REDACTED_DECISION_OS_BODY.to_owned(),
                )
            } else {
                (format!("Decision needed: {}", summary.title), preview)
            };
            let os_payload = OsNotificationPayload {
                title,
                body,
                deep_link_uri: format!("flm://conversation/{}", summary.id.as_str()),
                conversation_id: summary.id.clone(),
                is_redacted: redact,
            };
            if let Err(err) = self.sink.notify_os(&os_payload) {
                tracing::warn!("failed to dispatch OS decision notification: {err}");
            }
        }

        if is_focused { None } else { Some(alert) }
    }

    /// Evaluates a completed turn on `summary`.
    /// Dispatches an in-app alert and/or OS notification only when `is_focused == false` and
    /// `duration_secs >= config.min_background_duration_secs`.
    pub fn on_turn_completed(
        &self,
        summary: &ConversationSummary,
        duration_secs: u64,
        is_focused: bool,
    ) -> Option<AttentionAlert> {
        if is_focused {
            return None;
        }
        let cfg = self.config();
        if !cfg.notify_on_background_turn_complete
            || duration_secs < cfg.min_background_duration_secs
        {
            return None;
        }
        let now_ms = current_timestamp_millis();
        let preview = summary
            .last_message_preview
            .clone()
            .unwrap_or_else(|| "Turn completed.".to_owned());
        let alert = AttentionAlert {
            alert_id: format!("alert-done-{}-{now_ms}", summary.id.as_str()),
            conversation_id: summary.id.clone(),
            conversation_title: summary.title.clone(),
            kind: AttentionAlertKind::BackgroundTurnCompleted {
                unread_turn_count: summary.unread_turn_count.max(1),
                duration_secs,
            },
            preview: preview.clone(),
            timestamp_ms: now_ms,
        };

        if cfg.in_app_completion_banners {
            let mut guard = match self.active_alerts.lock() {
                Ok(g) => g,
                Err(p) => p.into_inner(),
            };
            guard.push(alert.clone());
        }

        if duration_secs >= cfg.min_background_duration_secs && cfg.os_notifications_on_completion {
            let redact = self.anonymous_mode.load(Ordering::Relaxed)
                || cfg.redact_preview_in_os_notifications;
            let (title, body) = if redact {
                (
                    REDACTED_COMPLETION_OS_TITLE.to_owned(),
                    REDACTED_COMPLETION_OS_BODY.to_owned(),
                )
            } else {
                (format!("Reply ready: {}", summary.title), preview)
            };
            let os_payload = OsNotificationPayload {
                title,
                body,
                deep_link_uri: format!("flm://conversation/{}", summary.id.as_str()),
                conversation_id: summary.id.clone(),
                is_redacted: redact,
            };
            if let Err(err) = self.sink.notify_os(&os_payload) {
                tracing::warn!("failed to dispatch OS completion notification: {err}");
            }
        }

        Some(alert)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{overview::UnreadBadgeKind, tree::ConversationTree, types::PresetId};

    #[test]
    fn on_turn_completed_respects_os_notifications_on_completion_false() {
        let sink = Arc::new(InMemoryNotificationSink::new());
        let sink_dyn: Arc<dyn HostNotificationSink> = sink.clone();
        let cfg = NotificationConfig {
            notify_on_background_turn_complete: true,
            in_app_completion_banners: true,
            os_notifications_on_completion: false,
            min_background_duration_secs: 5,
            ..NotificationConfig::default()
        };

        let hub = DecisionAndAttentionHub::new(cfg, false, sink_dyn);
        let mut summary =
            ConversationTree::new(ConversationId::new("conv-bg-test"), PresetId::assistant())
                .summary();
        summary.last_message_preview = Some("Finished background analysis.".to_owned());
        summary.unread_badge = UnreadBadgeKind::CompletedUnread;
        summary.unread_turn_count = 1;

        let alert = hub.on_turn_completed(&summary, 10, false).expect(
            "in-app alert should still be returned when notify_on_background_turn_complete is true",
        );
        assert_eq!(alert.conversation_id, summary.id);
        assert!(
            sink.dispatched_notifications().is_empty(),
            "OS notification must be suppressed when os_notifications_on_completion is false"
        );
    }
}
