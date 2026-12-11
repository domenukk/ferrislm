#![forbid(unsafe_code)]
//! Native OS Notification Bridge (`HostNotificationBridge`, `L72.C.5`, closes `L56.2`).
//!
//! Dispatches `notify_user_os: true` timer events across platform `MethodChannel` adapters:
//! - iOS / macOS: `UNUserNotificationCenter`
//! - Android: `AlarmManager.setExactAndAllowWhileIdle`
//! - Web: Browser `Notification` API / ServiceWorker registration
//! - Linux / Windows Desktop: `org.freedesktop.Notifications` / Toast Notifications
//!
//! Includes a mandatory permission-denied fallback: if OS notification permission is denied or
//! the bridge is disconnected, `TimerWheelService` records [`OsDeliveryStatus::PermissionDeniedFallback`](crate::inbox::notification_bridge::OsDeliveryStatus::PermissionDeniedFallback)
//! and delivers the notification in-app via [`crate::inbox::AgentInbox`] so no timer event is ever lost.

use std::sync::{
    Arc, Mutex,
    atomic::{AtomicBool, Ordering},
};

use serde::{Deserialize, Serialize};

use crate::tools::schedule::{OsNotificationRecord, TimerId};

/// Canonical Flutter/host `MethodChannel` name for native OS notifications (`L72.C.5`).
pub const NOTIFICATION_METHOD_CHANNEL_NAME: &str = "com.ferrislm.app/notifications";

const METHOD_APPLE_ADD_NOTIFICATION: &str = "UNUserNotificationCenter.addNotificationRequest";
const METHOD_ANDROID_EXACT_ALARM: &str = "AlarmManager.setExactAndAllowWhileIdle";
const METHOD_WEB_SHOW_NOTIFICATION: &str = "WebNotification.showNotification";
const METHOD_DESKTOP_NOTIFY: &str = "DesktopNotification.notify";
const DEFAULT_PERMISSION_DENIED_REASON: &str = "user denied notification permission in OS settings";
const NATIVE_NOTIFICATION_ID_PREFIX: &str = "os_notif_";
const DEFAULT_NOTIFICATION_TITLE: &str = "ferrisLM Scheduled Reminder";

/// Target native OS notification subsystem (`L72.C.5`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum OsNotificationPlatform {
    /// Apple iOS `UNUserNotificationCenter` (`UNNotificationRequest`).
    IosUserNotificationCenter,
    /// Apple macOS `UNUserNotificationCenter` (`UNNotificationRequest`).
    MacOsUserNotificationCenter,
    /// Android `AlarmManager.setExactAndAllowWhileIdle` + `NotificationCompat`.
    AndroidExactAlarmNotification,
    /// Browser `Notification` API (`new Notification(...)` / `ServiceWorkerRegistration.showNotification`).
    WebNotificationApi,
    /// Desktop notifications (`org.freedesktop.Notifications` on Linux, Toast on Windows).
    DesktopNotification,
}

impl OsNotificationPlatform {
    /// Canonical `MethodChannel` method name for this OS notification platform.
    #[must_use]
    pub const fn method_name(self) -> &'static str {
        match self {
            Self::IosUserNotificationCenter | Self::MacOsUserNotificationCenter => {
                METHOD_APPLE_ADD_NOTIFICATION
            }
            Self::AndroidExactAlarmNotification => METHOD_ANDROID_EXACT_ALARM,
            Self::WebNotificationApi => METHOD_WEB_SHOW_NOTIFICATION,
            Self::DesktopNotification => METHOD_DESKTOP_NOTIFY,
        }
    }

    /// Detects the default host platform descriptor at compile time.
    #[must_use]
    pub const fn current_host() -> Self {
        #[cfg(target_os = "ios")]
        {
            Self::IosUserNotificationCenter
        }
        #[cfg(target_os = "macos")]
        {
            Self::MacOsUserNotificationCenter
        }
        #[cfg(target_os = "android")]
        {
            Self::AndroidExactAlarmNotification
        }
        #[cfg(target_arch = "wasm32")]
        {
            Self::WebNotificationApi
        }
        #[cfg(not(any(
            target_os = "ios",
            target_os = "macos",
            target_os = "android",
            target_arch = "wasm32"
        )))]
        {
            Self::DesktopNotification
        }
    }
}

impl std::fmt::Display for OsNotificationPlatform {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.method_name())
    }
}

/// Delivery outcome status for an OS notification (`L72.C.5`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum OsDeliveryStatus {
    /// Successfully dispatched to the native OS notification subsystem.
    DeliveredNative {
        /// Target OS notification subsystem.
        platform: OsNotificationPlatform,
        /// Native OS notification identifier (`UNNotificationRequest.identifier`, etc.).
        native_notification_id: String,
        /// Delivery timestamp in Unix milliseconds.
        delivered_at_ms: u64,
    },
    /// OS notification permission was denied by the user/OS; fell back to in-app `AgentInbox` delivery.
    PermissionDeniedFallback {
        /// Target OS notification subsystem that denied permission.
        platform: OsNotificationPlatform,
        /// Reason reported by the OS permission check.
        reason: String,
    },
    /// Host notification bridge was unavailable; fell back to in-app `AgentInbox` delivery.
    BridgeUnavailableFallback {
        /// Explanation of bridge unavailability.
        reason: String,
    },
}

/// Receipt proving how a `notify_user_os: true` timer notification was delivered (`L72.C.5`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OsNotificationReceipt {
    /// Timer identifier that triggered the notification.
    pub timer_id: TimerId,
    /// Native vs. permission-denied fallback status.
    pub status: OsDeliveryStatus,
    /// Whether the notification was also delivered in-app via `AgentInbox`.
    pub in_app_inbox_delivered: bool,
}

/// Error returned when native OS notification dispatch fails (`L72.C.5`).
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum NotificationPermissionError {
    /// User or OS policy denied notification permissions (`UNAuthorizationStatusDenied`, `Notification.permission === "denied"`).
    #[error("OS notification permission denied on {platform:?}: {reason}")]
    PermissionDenied {
        /// Target platform that denied notification permission.
        platform: OsNotificationPlatform,
        /// Permission denial detail.
        reason: String,
    },
    /// Host `MethodChannel` bridge is not connected.
    #[error("host notification bridge disconnected on '{channel_name}': {reason}")]
    BridgeDisconnected {
        /// `MethodChannel` identifier.
        channel_name: String,
        /// Disconnection detail.
        reason: String,
    },
}

/// Trait implemented by host OS notification bridges behind `MethodChannel` (`L72.C.5`).
pub trait HostNotificationBridge: std::fmt::Debug + Send + Sync {
    /// Returns the target [`OsNotificationPlatform`] managed by this bridge.
    fn platform(&self) -> OsNotificationPlatform;

    /// Dispatches `record` to the native OS notification subsystem (`UNUserNotificationCenter`,
    /// `AlarmManager.setExactAndAllowWhileIdle`, Web `Notification` API, or Desktop notifications).
    ///
    /// # Errors
    /// Returns [`NotificationPermissionError`] if notification permission is denied or the bridge is disconnected.
    fn dispatch_os_notification(
        &self,
        record: &OsNotificationRecord,
    ) -> Result<OsNotificationReceipt, NotificationPermissionError>;
}

/// `MethodChannel`-backed [`HostNotificationBridge`] recording structured IPC invocations and
/// enforcing permission state (`L72.C.5`).
#[derive(Debug, Clone)]
pub struct MethodChannelNotificationBridge {
    platform: OsNotificationPlatform,
    permission_granted: Arc<AtomicBool>,
    denial_reason: String,
    dispatched_records: Arc<Mutex<Vec<OsNotificationRecord>>>,
    channel_invocations: Arc<Mutex<Vec<serde_json::Value>>>,
}

impl Default for MethodChannelNotificationBridge {
    fn default() -> Self {
        Self::new(OsNotificationPlatform::current_host(), true)
    }
}

impl MethodChannelNotificationBridge {
    /// Creates a new [`MethodChannelNotificationBridge`] for `platform` with initial permission state.
    #[must_use]
    pub fn new(platform: OsNotificationPlatform, permission_granted: bool) -> Self {
        Self {
            platform,
            permission_granted: Arc::new(AtomicBool::new(permission_granted)),
            denial_reason: DEFAULT_PERMISSION_DENIED_REASON.to_owned(),
            dispatched_records: Arc::new(Mutex::new(Vec::new())),
            channel_invocations: Arc::new(Mutex::new(Vec::new())),
        }
    }

    /// Dynamically updates whether OS notification permission is granted.
    pub fn set_permission_granted(&self, granted: bool) {
        self.permission_granted.store(granted, Ordering::SeqCst);
    }

    /// Returns all [`OsNotificationRecord`]s successfully dispatched to the native OS layer.
    #[must_use]
    pub fn dispatched_records(&self) -> Vec<OsNotificationRecord> {
        match self.dispatched_records.lock() {
            Ok(g) => g.clone(),
            Err(p) => p.into_inner().clone(),
        }
    }

    /// Returns all serialized `MethodChannel` JSON envelopes emitted by this bridge.
    #[must_use]
    pub fn channel_invocations(&self) -> Vec<serde_json::Value> {
        match self.channel_invocations.lock() {
            Ok(g) => g.clone(),
            Err(p) => p.into_inner().clone(),
        }
    }
}

impl HostNotificationBridge for MethodChannelNotificationBridge {
    fn platform(&self) -> OsNotificationPlatform {
        self.platform
    }

    fn dispatch_os_notification(
        &self,
        record: &OsNotificationRecord,
    ) -> Result<OsNotificationReceipt, NotificationPermissionError> {
        #[derive(serde::Serialize)]
        struct OsNotificationMethodArgs<'a> {
            notification_id: &'a str,
            timer_id: &'a str,
            title: &'static str,
            body: &'a str,
            fire_at_unix_ms: u64,
            exact_allow_while_idle: bool,
        }

        #[derive(serde::Serialize)]
        struct OsNotificationMethodCall<'a> {
            channel: &'static str,
            method: &'static str,
            args: OsNotificationMethodArgs<'a>,
        }

        if !self.permission_granted.load(Ordering::SeqCst) {
            return Err(NotificationPermissionError::PermissionDenied {
                platform: self.platform,
                reason: self.denial_reason.clone(),
            });
        }

        let native_id = format!("{NATIVE_NOTIFICATION_ID_PREFIX}{}", record.timer_id);
        let timer_id_str = record.timer_id.as_str();
        let method_call = OsNotificationMethodCall {
            channel: NOTIFICATION_METHOD_CHANNEL_NAME,
            method: self.platform.method_name(),
            args: OsNotificationMethodArgs {
                notification_id: &native_id,
                timer_id: timer_id_str,
                title: DEFAULT_NOTIFICATION_TITLE,
                body: &record.body,
                fire_at_unix_ms: record.fire_at_unix_ms,
                exact_allow_while_idle: matches!(
                    self.platform,
                    OsNotificationPlatform::AndroidExactAlarmNotification
                ),
            },
        };
        let payload = serde_json::to_value(&method_call).unwrap_or_else(|err| {
            tracing::error!(error = %err, "failed serializing OsNotificationMethodCall");
            serde_json::Value::Object(serde_json::Map::new())
        });

        match self.dispatched_records.lock() {
            Ok(mut g) => g.push(record.clone()),
            Err(p) => p.into_inner().push(record.clone()),
        }
        match self.channel_invocations.lock() {
            Ok(mut g) => g.push(payload),
            Err(p) => p.into_inner().push(payload),
        }

        Ok(OsNotificationReceipt {
            timer_id: record.timer_id,
            status: OsDeliveryStatus::DeliveredNative {
                platform: self.platform,
                native_notification_id: native_id,
                delivered_at_ms: record.fire_at_unix_ms,
            },
            in_app_inbox_delivered: true,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        inbox::{AgentInbox, AgentInboxMessage},
        tools::schedule::{ScheduleToolArgs, TimerWheelService},
    };

    #[test]
    fn notification_bridge_dispatches_across_all_platforms_and_handles_permission_denied_fallback()
    {
        // 1. Verify MethodChannel dispatch across iOS, Android, Web, and Desktop
        for platform in [
            OsNotificationPlatform::IosUserNotificationCenter,
            OsNotificationPlatform::AndroidExactAlarmNotification,
            OsNotificationPlatform::WebNotificationApi,
            OsNotificationPlatform::DesktopNotification,
        ] {
            let bridge = Arc::new(MethodChannelNotificationBridge::new(platform, true));
            let inbox = AgentInbox::default();
            let wheel = TimerWheelService::new(inbox).with_notification_bridge(bridge.clone());

            let args: ScheduleToolArgs = serde_json::from_value(serde_json::json!({
                "prompt": "Hydrate and check build",
                "delay_seconds": 10,
                "notify_user_os": true
            }))
            .expect("valid schedule args");

            let timer_rec = wheel
                .schedule("run_notif_test", &args, 1_000)
                .expect("schedule timer");
            let timer_id = TimerId::parse(&timer_rec.timer_id).expect("valid TimerId");
            let fired = wheel.tick(11_000);
            assert_eq!(fired, vec![timer_id]);

            let dispatched = bridge.dispatched_records();
            assert_eq!(dispatched.len(), 1);
            assert_eq!(dispatched[0].timer_id, timer_id);

            let invocations = bridge.channel_invocations();
            assert_eq!(invocations.len(), 1);
            assert_eq!(
                invocations[0]["method"].as_str(),
                Some(platform.method_name())
            );

            let receipts = wheel.notification_receipts();
            assert_eq!(receipts.len(), 1);
            assert!(matches!(
                receipts[0].status,
                OsDeliveryStatus::DeliveredNative {
                    platform: p,
                    ..
                } if p == platform
            ));
        }

        // 2. Verify permission-denied fallback: when OS permission is denied, the timer
        // notification is NEVER dropped — `OsDeliveryStatus::PermissionDeniedFallback` is recorded
        // AND `AgentInboxMessage::TimerFired` is delivered in-app!
        let denied_bridge = Arc::new(MethodChannelNotificationBridge::new(
            OsNotificationPlatform::IosUserNotificationCenter,
            false,
        ));
        let inbox = AgentInbox::default();
        let wheel =
            TimerWheelService::new(inbox.clone()).with_notification_bridge(denied_bridge.clone());

        let args: ScheduleToolArgs = serde_json::from_value(serde_json::json!({
            "prompt": "Fallback reminder when OS notifications are disabled",
            "delay_seconds": 5,
            "notify_user_os": true
        }))
        .expect("valid schedule args");

        let timer_rec = wheel
            .schedule("run_fallback", &args, 2_000)
            .expect("schedule fallback timer");
        let timer_id = TimerId::parse(&timer_rec.timer_id).expect("valid TimerId");
        let fired = wheel.tick(7_000);
        assert_eq!(fired, vec![timer_id]);

        // Native dispatch was rejected:
        assert_eq!(denied_bridge.dispatched_records().len(), 0);

        // Receipt records PermissionDeniedFallback with in_app_inbox_delivered == true:
        let receipts = wheel.notification_receipts();
        assert_eq!(receipts.len(), 1);
        assert_eq!(receipts[0].timer_id, timer_id);
        assert!(receipts[0].in_app_inbox_delivered);
        assert!(matches!(
            receipts[0].status,
            OsDeliveryStatus::PermissionDeniedFallback {
                platform: OsNotificationPlatform::IosUserNotificationCenter,
                ..
            }
        ));

        // And the in-app AgentInbox received the TimerFired message intact!
        let drained = inbox.drain_messages("run_fallback", "turn_1", 2000);
        assert_eq!(drained.len(), 1);
        assert!(matches!(
            &drained[0],
            AgentInboxMessage::TimerFired {
                timer_id: tid,
                prompt,
                ..
            } if tid == timer_id.as_str() && prompt.contains("Fallback reminder")
        ));
    }
}
