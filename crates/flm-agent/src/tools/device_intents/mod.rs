#![forbid(unsafe_code)]
//! Strongly-typed mobile and OS intent dispatch and event subscription runtime.
//!
//! Covers dynamic `BroadcastReceiver` subscriptions (`evt_*`), dual-phase asynchronous
//! Activity/Shortcut response capture (`int_*`), and bidirectional AI intents (`AiIntentEnvelope`).

use std::{
    collections::{BTreeMap, VecDeque},
    sync::{
        Arc, Mutex,
        atomic::{AtomicU64, Ordering},
    },
    time::Duration,
};

use serde::{Deserialize, Serialize};

use crate::{
    durable::{AsyncHandle, IntentId, SubscriptionId},
    inbox::{AgentInbox, AgentInboxMessage},
    permission::Permission,
    provenance::Provenance,
    tool::ToolError,
    types::ToolName,
};

/// Canonical tool name for Android Intent & Broadcast dispatch (`android_intent`).
pub const TOOL_NAME_ANDROID_INTENT: &str = "android_intent";
/// Canonical tool name for dynamic Android `BroadcastReceiver` registration (`android_broadcast_subscribe`).
pub const TOOL_NAME_ANDROID_BROADCAST_SUBSCRIBE: &str = "android_broadcast_subscribe";
/// Canonical tool name for Apple Shortcuts & `x-callback-url` invocation (`ios_shortcut`).
pub const TOOL_NAME_IOS_SHORTCUT: &str = "ios_shortcut";
/// Canonical tool name for iOS Lock Screen & Dynamic Island `ActivityKit` Live Activities (`ios_live_activity`).
pub const TOOL_NAME_IOS_LIVE_ACTIVITY: &str = "ios_live_activity";
/// Canonical tool name for replying to inbound OS AI Intents (`ai_intent_reply`).
pub const TOOL_NAME_AI_INTENT_REPLY: &str = "ai_intent_reply";
/// Canonical tool name for polling buffered broadcast events and inbound AI Intents (`mobile_events_poll`).
pub const TOOL_NAME_MOBILE_EVENTS_POLL: &str = "mobile_events_poll";

/// Default inline short-wait timeout (in milliseconds) before promoting an intent to `PendingAsync` (`int_*`).
pub const DEFAULT_INTENT_AWAIT_TIMEOUT_MS: u64 = 2_500;
/// Maximum number of broadcast events retained per subscription ring buffer.
pub const MAX_BUFFERED_BROADCAST_EVENTS: usize = 64;
/// Default minimum interval (debounce window) between identical broadcast deliveries in milliseconds.
pub const DEFAULT_BROADCAST_DEBOUNCE_MS: u64 = 250;
/// Standard Android `Activity.RESULT_OK` integer constant (`-1`).
pub const ANDROID_RESULT_OK: i32 = -1;
/// Default owner run identifier for standalone [`MobileIntentRuntimeHandle`] instances.
pub(super) const DEFAULT_OWNER_RUN_ID: &str = "main";
/// Self-package identifier blocked from outbound Android intent targeting.
pub const SELF_ANDROID_PACKAGE_NAME: &str = "com.ferrislm.app";
/// Action namespace prefix permitted for explicit intra-app automation broadcasts.
pub const SELF_ACTION_BROADCAST_PREFIX: &str = "com.ferrislm.action.";

/// Allowlisted Android intent actions permitted for outbound `android_intent` dispatch.
pub const ALLOWED_ANDROID_INTENT_ACTIONS: &[&str] = &[
    "android.intent.action.VIEW",
    "android.intent.action.SEND",
    "android.intent.action.SEND_MULTIPLE",
    "android.intent.action.SENDTO",
    "android.intent.action.DIAL",
    "android.intent.action.PICK",
    "android.intent.action.GET_CONTENT",
    "android.intent.action.OPEN_DOCUMENT",
    "android.intent.action.CREATE_DOCUMENT",
    "android.intent.action.INSERT",
    "android.intent.action.EDIT",
    "android.intent.action.SEARCH",
    "android.intent.action.WEB_SEARCH",
    "android.intent.action.SET_ALARM",
    "android.intent.action.SET_TIMER",
    "android.intent.action.SHOW_ALARMS",
    "android.intent.action.MAIN",
    "android.provider.MediaStore.ACTION_IMAGE_CAPTURE",
    "com.termux.RUN_COMMAND",
];

/// Explicitly blocked dangerous Android intent actions.
pub const DENIED_ANDROID_INTENT_ACTIONS: &[&str] = &[
    "android.intent.action.CALL",
    "android.intent.action.CALL_PRIVILEGED",
    "android.intent.action.CALL_EMERGENCY",
    "android.intent.action.NEW_OUTGOING_CALL",
    "android.intent.action.DELETE",
    "android.intent.action.UNINSTALL_PACKAGE",
    "android.intent.action.INSTALL_PACKAGE",
    "android.intent.action.REQUEST_DELETE_PACKAGES",
    "android.intent.action.FACTORY_RESET",
    "android.intent.action.MASTER_CLEAR",
    "android.intent.action.REBOOT",
    "android.intent.action.ACTION_REQUEST_SHUTDOWN",
    "android.intent.action.SEND_SMS",
];

/// Allowlisted URI schemes permitted in outbound `android_intent` `data_uri` values.
pub const ALLOWED_ANDROID_INTENT_URI_SCHEMES: &[&str] = &[
    "https", "http", "geo", "maps", "mailto", "sms", "smsto", "tel", "content", "market",
];

/// Explicitly blocked dangerous URI schemes (`file:`, `intent:`, `javascript:`, `data:`, `android-app:`, `vbscript:`).
pub const DENIED_INTENT_URI_SCHEMES: &[&str] = &[
    "file",
    "intent",
    "javascript",
    "data",
    "android-app",
    "vbscript",
];

/// Allowlisted explicit Android components permitted when `component_name` is supplied.
pub const ALLOWED_EXPLICIT_ANDROID_COMPONENTS: &[&str] = &["com.termux.app.RunCommandService"];

/// Strongly-typed value inside an Android `Intent` extras bundle, iOS Shortcut dictionary, or `AiIntentEnvelope`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(untagged)]
pub enum IntentExtraValue {
    /// Boolean extra (`putExtra(key, bool)`).
    Bool(bool),
    /// 64-bit signed integer extra (`putExtra(key, long)` / `int`).
    Int64(i64),
    /// 64-bit floating-point extra (`putExtra(key, double)`).
    Float64(f64),
    /// UTF-8 string extra (`putExtra(key, String)`).
    String(String),
    /// Homogeneous list of UTF-8 strings (`putStringArrayListExtra`).
    StringList(Vec<String>),
}

/// Delivery mode for [`AndroidIntentTool`] (`android_intent`).
#[derive(
    Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize, schemars::JsonSchema,
)]
#[serde(rename_all = "snake_case")]
pub enum AndroidDeliveryMode {
    /// Launches a visual or background `Activity` (`Context.startActivity`).
    #[default]
    StartActivity,
    /// Launches an `Activity` via `ActivityResultLauncher`, waiting up to `await_timeout_ms` inline
    /// and promoting to a reactive `AgentInbox` `IntentId` (`int_0001`) if still pending.
    StartActivityForResult,
    /// Emits an explicit or implicit broadcast (`Context.sendBroadcast`).
    SendBroadcast,
    /// Queries `PackageManager.queryIntentActivities` and `queryBroadcastReceivers` without launching.
    QueryHandlers,
}

/// Discovered Android `PackageManager` or iOS URL scheme handler metadata.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct ResolvedIntentHandlerDto {
    /// Application package name or bundle identifier (e.g. `"com.termux"`, `"com.google.android.apps.maps"`).
    pub package_name: String,
    /// Fully qualified component or Activity class name.
    pub component_name: String,
    /// Human-readable application label.
    pub label: String,
    /// Supported intent actions registered in the package manifest.
    pub supported_actions: Vec<String>,
    /// Whether the component is exported for external invocation.
    pub exported: bool,
}

/// Strongly-typed outcome returned by [`AndroidIntentTool`] (`android_intent`) and [`IosShortcutTool`] (`ios_shortcut`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum IntentDispatchOutcome {
    /// Target Activity or Shortcut finished within `await_timeout_ms` and returned structured output inline.
    Completed {
        /// Durable correlation handle (`int_0001`).
        intent_id: IntentId,
        /// Resolved package/component or Shortcut name.
        resolved_handler: String,
        /// Android `resultCode` (`-1` = `RESULT_OK`) or `0` on iOS success.
        result_code: i32,
        /// Optional returned `Intent.getDataString` or Shortcut output URI.
        data_uri: Option<String>,
        /// Strongly-typed returned extras bundle.
        extras: BTreeMap<String, IntentExtraValue>,
        /// True when output originated from an external application (enforces taint tracking).
        tainted: bool,
    },
    /// Target Activity or Shortcut is still running asynchronously (e.g. awaiting human UI interaction).
    /// Registered in `AgentInbox` under `intent_id` (`int_0001`); the agent will wake reactively on completion.
    PendingAsync {
        /// Durable correlation handle (`int_0001`) registered in `AgentInbox`.
        intent_id: IntentId,
        /// Resolved package/component or Shortcut name.
        resolved_handler: String,
    },
    /// Fire-and-forget `StartActivity` or `SendBroadcast` was dispatched immediately.
    Dispatched {
        /// Resolved package/component or broadcast action.
        resolved_handler: String,
        /// Number of in-process/bridge `BroadcastReceiver` subscriptions matched.
        broadcast_receivers_notified: usize,
    },
    /// Result of `AndroidDeliveryMode::QueryHandlers`.
    HandlersDiscovered {
        /// Matching installed components capable of handling the intent.
        handlers: Vec<ResolvedIntentHandlerDto>,
    },
}

/// Strongly-typed arguments for [`AndroidIntentTool`] (`android_intent`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct AndroidIntentArgs {
    /// Delivery mode (`start_activity`, `start_activity_for_result`, `send_broadcast`, `query_handlers`).
    #[serde(default)]
    pub mode: AndroidDeliveryMode,
    /// Android intent action (e.g. `"android.intent.action.VIEW"`, `"com.termux.RUN_COMMAND"`).
    pub action: String,
    /// Optional explicit target package name (e.g. `"com.termux"`).
    #[serde(default)]
    pub package_name: Option<String>,
    /// Optional explicit component class name.
    #[serde(default)]
    pub component_name: Option<String>,
    /// Optional data URI (`geo:0,0?q=Zurich`, `content://...`, `https://...`).
    #[serde(default)]
    pub data_uri: Option<String>,
    /// Optional MIME type (`text/plain`, `application/pdf`).
    #[serde(default)]
    pub mime_type: Option<String>,
    /// Optional intent categories (`android.intent.category.DEFAULT`, `BROWSABLE`).
    #[serde(default)]
    pub categories: Vec<String>,
    /// Strongly-typed key-value extras bundle (`putExtra`).
    #[serde(default)]
    pub extras: BTreeMap<String, IntentExtraValue>,
    /// Maximum inline wait duration in milliseconds for `start_activity_for_result` before promoting to `PendingAsync` (`int_*`).
    #[serde(default)]
    pub await_timeout_ms: Option<u64>,
}

/// Strongly-typed arguments for [`AndroidBroadcastSubscribeTool`] (`android_broadcast_subscribe`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct AndroidBroadcastSubscribeArgs {
    /// Broadcast actions to subscribe to (e.g. `["android.intent.action.BATTERY_LOW", "com.ferrislm.action.AI_INTENT"]`).
    pub actions: Vec<String>,
    /// Optional intent categories filter.
    #[serde(default)]
    pub categories: Vec<String>,
    /// Optional sender package filter.
    #[serde(default)]
    pub sender_package_filter: Option<String>,
    /// Minimum interval in milliseconds between deliveries of the same action (debounce window).
    #[serde(default)]
    pub min_interval_ms: Option<u64>,
}

/// Strongly-typed result returned by [`AndroidBroadcastSubscribeTool`] (`android_broadcast_subscribe`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct AndroidBroadcastSubscribeResult {
    /// Durable subscription handle (`evt_0001`) registered in `AgentInbox`.
    pub subscription_id: SubscriptionId,
    /// Subscribed Android broadcast actions.
    pub actions: Vec<String>,
    /// Effective debounce interval in milliseconds.
    pub min_interval_ms: u64,
}

/// Recorded broadcast event captured by a registered `BroadcastReceiver` subscription (`evt_*`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct BroadcastEventRecord {
    /// Subscription handle (`evt_0001`) that matched this broadcast.
    pub subscription_id: SubscriptionId,
    /// Broadcast action string.
    pub action: String,
    /// Optional package name that emitted the broadcast.
    pub sender_package: Option<String>,
    /// Optional broadcast data URI.
    pub data_uri: Option<String>,
    /// Strongly-typed broadcast extras map.
    pub extras: BTreeMap<String, IntentExtraValue>,
    /// Timestamp (epoch ms) when the broadcast was captured.
    pub received_at_ms: u64,
    /// Always `true` when received from an external package so taint gates apply.
    pub tainted: bool,
}

/// Strongly-typed arguments for [`IosShortcutTool`] (`ios_shortcut`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct IosShortcutArgs {
    /// Exact name of the Apple Shortcut in the user's Shortcuts library.
    pub name: String,
    /// Optional structured or text input passed to the Shortcut.
    #[serde(default)]
    pub input: BTreeMap<String, IntentExtraValue>,
    /// Whether to await the Shortcut's return payload via `x-callback-url` (`ferrislm://intent-result/<int_id>`).
    #[serde(default = "default_true")]
    pub wait_for_output: bool,
    /// Maximum inline wait duration in milliseconds before promoting to `PendingAsync` (`int_*`).
    #[serde(default)]
    pub await_timeout_ms: Option<u64>,
}

const fn default_true() -> bool {
    true
}

/// Operation kind for [`IosLiveActivityTool`] (`ios_live_activity`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum IosLiveActivityOperation {
    /// Starts a new Lock Screen & Dynamic Island Live Activity (`Activity.request`).
    Start,
    /// Updates an existing Live Activity (`activity.update`).
    Update,
    /// Ends and dismisses an existing Live Activity (`activity.end`).
    End,
}

/// Strongly-typed arguments for [`IosLiveActivityTool`] (`ios_live_activity`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct IosLiveActivityArgs {
    /// Unique Live Activity identifier (e.g. `"swarm_run_01"`).
    pub activity_id: String,
    /// Operation (`start`, `update`, `end`).
    pub operation: IosLiveActivityOperation,
    /// Primary headline displayed on the Lock Screen and Dynamic Island.
    pub title: String,
    /// Optional subtitle or active step description.
    #[serde(default)]
    pub subtitle: Option<String>,
    /// Optional normalized progress (`0.0..=1.0`).
    #[serde(default)]
    pub progress: Option<f32>,
    /// Optional compact trailing badge (e.g. `"78 tok/s"` or `"3 agents"`).
    #[serde(default)]
    pub badge_text: Option<String>,
}

/// Strongly-typed state snapshot returned by [`IosLiveActivityTool`] (`ios_live_activity`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct IosLiveActivityStateDto {
    /// Unique Live Activity identifier.
    pub activity_id: String,
    /// Last operation applied.
    pub operation: IosLiveActivityOperation,
    /// Primary headline.
    pub title: String,
    /// Optional subtitle.
    pub subtitle: Option<String>,
    /// Clamped progress value (`0.0..=1.0`).
    pub progress: Option<f32>,
    /// Optional trailing badge text.
    pub badge_text: Option<String>,
    /// True while the Live Activity remains visible on the Lock Screen / Dynamic Island.
    pub active: bool,
}

/// Category of inbound OS AI Intent (`OS -> ferrisLM`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum AiIntentKind {
    /// Android `ACTION_PROCESS_TEXT` or macOS/iOS text selection transformation service.
    ProcessSelectedText,
    /// Android `ACTION_SEND` / `ACTION_SEND_MULTIPLE` or iOS Share Extension payload.
    ShareSheetPayload,
    /// Android `ACTION_ASSIST` / default digital assistant gesture or iOS Action Button / `AppIntent`.
    AssistInvocation,
    /// Explicit automation trigger (`com.ferrislm.action.AI_INTENT` from Tasker, `MacroDroid`, Termux, or Shortcuts).
    AutomationTrigger,
    /// User tapped an interactive action button on an agent notification.
    NotificationAction,
}

/// Strongly-typed envelope representing an inbound OS AI Intent (`OS -> ferrisLM`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct AiIntentEnvelope {
    /// Assigned durable handle (`int_0001`) used by `ai_intent_reply` to return data to the caller.
    pub intent_id: IntentId,
    /// Original native OS plugin intent identifier (preserved for `ai_intent_reply` correlation).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub native_intent_id: Option<String>,
    /// Category of AI intent.
    pub kind: AiIntentKind,
    /// Source package name or bundle ID (`"com.google.android.gm"`, `"com.apple.mobilenotes"`, etc.).
    pub source_package: Option<String>,
    /// Optional user or automation instruction prompt.
    pub instruction: Option<String>,
    /// Selected text passed via `EXTRA_PROCESS_TEXT` or Share Sheet.
    pub selected_text: Option<String>,
    /// Shared file or content URIs (`content://...`, `file://...`).
    #[serde(default)]
    pub shared_uris: Vec<String>,
    /// Additional structured extras provided by the caller.
    #[serde(default)]
    pub extras: BTreeMap<String, IntentExtraValue>,
    /// True when the calling Activity/Shortcut is awaiting a synchronous/asynchronous reply (`setResult`).
    pub expects_reply: bool,
    /// Always true when received from an external package (enforces dynamic taint tracking).
    pub tainted: bool,
}

/// Strongly-typed arguments for [`AiIntentReplyTool`] (`ai_intent_reply`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct AiIntentReplyArgs {
    /// The `IntentId` (`int_0001`) of the inbound `AiIntentEnvelope` being answered.
    pub intent_id: IntentId,
    /// Optional replacement text returned via Android `Intent.EXTRA_PROCESS_TEXT` or iOS Shortcut output.
    #[serde(default)]
    pub replacement_text: Option<String>,
    /// Optional structured result extras returned to the calling Activity or Shortcut.
    #[serde(default)]
    pub result_extras: BTreeMap<String, IntentExtraValue>,
}

/// Strongly-typed response returned by [`AiIntentReplyTool`] (`ai_intent_reply`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct AiIntentReplyResult {
    /// Answered `IntentId` (`int_0001`).
    pub intent_id: IntentId,
    /// Source package or handler that received the reply.
    pub delivered_to: String,
    /// Replacement text delivered, if any.
    pub replacement_text: Option<String>,
    /// Structured result extras delivered.
    pub result_extras: BTreeMap<String, IntentExtraValue>,
}

/// Strongly-typed arguments for [`MobileEventsPollTool`] (`mobile_events_poll`).
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize, schemars::JsonSchema)]
pub struct MobileEventsPollArgs {
    /// Optional `SubscriptionId` (`evt_0001`) to filter buffered broadcast events.
    #[serde(default)]
    pub subscription_id: Option<SubscriptionId>,
    /// Whether to drain (consume) the buffered broadcast events upon reading. Defaults to `true`.
    #[serde(default)]
    pub drain: Option<bool>,
}

/// Strongly-typed response from [`MobileEventsPollTool`] (`mobile_events_poll`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct MobileEventsPollResult {
    /// Captured Android/OS broadcast events matching the filter.
    pub broadcast_events: Vec<BroadcastEventRecord>,
    /// Active inbound `AiIntentEnvelope` requests awaiting processing or reply.
    pub pending_ai_intents: Vec<AiIntentEnvelope>,
    /// Active iOS Live Activities (`ActivityKit`).
    pub live_activities: Vec<IosLiveActivityStateDto>,
    /// True if any returned broadcast event or AI intent originated from an untrusted external source.
    pub tainted: bool,
}

/// Internal payload delivered when an async `StartActivityForResult` or `IosShortcut` completes.
#[derive(Debug, Clone)]
pub struct IntentCompletionPayload {
    /// Resolved handler identifier.
    pub resolved_handler: String,
    /// Result code (`-1` = `RESULT_OK`).
    pub result_code: i32,
    /// Optional data URI.
    pub data_uri: Option<String>,
    /// Returned extras map.
    pub extras: BTreeMap<String, IntentExtraValue>,
    /// Taint bit.
    pub tainted: bool,
}

type ActivityResponderFn =
    Arc<dyn Fn(&AndroidIntentArgs) -> Option<IntentCompletionPayload> + Send + Sync>;
type ShortcutResponderFn =
    Arc<dyn Fn(&IosShortcutArgs) -> Option<IntentCompletionPayload> + Send + Sync>;

#[derive(Debug)]
struct BroadcastSubscriptionEntry {
    subscription_id: SubscriptionId,
    actions: Vec<String>,
    sender_package_filter: Option<String>,
    min_interval_ms: u64,
    last_fired_by_action: BTreeMap<String, u64>,
}

/// Outbound Android intent dispatch queued by Rust for native host execution.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PendingAndroidIntentDispatch {
    /// Correlated `IntentId` (`int_0001`) when `args.mode == AndroidDeliveryMode::StartActivityForResult`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub intent_id: Option<IntentId>,
    /// Intent parameters (`mode`, `action`, `package_name`, `data_uri`, `extras`, etc.).
    #[serde(flatten)]
    pub args: AndroidIntentArgs,
}

/// Outbound `BroadcastReceiver` subscription queued by Rust for native host registration.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PendingBroadcastSubscription {
    /// Allocated subscription handle (`evt_0001`).
    pub subscription_id: SubscriptionId,
    /// Broadcast actions to register on the native host `BroadcastReceiver`.
    pub actions: Vec<String>,
    /// Minimum debounce interval in milliseconds.
    pub min_interval_ms: u64,
}

/// Outbound reply to an inbound OS AI intent queued by Rust for native host delivery.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PendingAiIntentReply {
    /// Target Rust `IntentId` (`int_0001`).
    pub intent_id: IntentId,
    /// Original native OS plugin intent identifier when received via `push_inbound_ai_intent`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub native_intent_id: Option<String>,
    /// Optional replacement text payload (`EXTRA_PROCESS_TEXT` / `EXTRA_TEXT`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub replacement_text: Option<String>,
}

/// Outbound Apple Shortcut (`ios_shortcut` / macOS `shortcuts`) dispatch queued by Rust for native host execution.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PendingIosShortcutDispatch {
    /// Correlated `IntentId` (`int_0001`) when `args.wait_for_output == true`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub intent_id: Option<IntentId>,
    /// Shortcut invocation arguments (`name`, `input`, `wait_for_output`, `await_timeout_ms`).
    #[serde(flatten)]
    pub args: IosShortcutArgs,
}

struct MobileIntentRuntimeState {
    installed_handlers: Vec<ResolvedIntentHandlerDto>,
    subscriptions: Vec<BroadcastSubscriptionEntry>,
    buffered_broadcasts: VecDeque<BroadcastEventRecord>,
    pending_ai_intents: BTreeMap<IntentId, AiIntentEnvelope>,
    completed_ai_replies: BTreeMap<IntentId, AiIntentReplyResult>,
    pending_android_intents: Vec<PendingAndroidIntentDispatch>,
    pending_broadcast_subscriptions: Vec<PendingBroadcastSubscription>,
    pending_ai_intent_replies: Vec<PendingAiIntentReply>,
    pending_ios_shortcuts: Vec<PendingIosShortcutDispatch>,
    pending_ios_live_activities: Vec<IosLiveActivityArgs>,
    live_activities: BTreeMap<String, IosLiveActivityStateDto>,
    pending_intent_waiters:
        BTreeMap<IntentId, tokio::sync::oneshot::Sender<IntentCompletionPayload>>,
    completed_intent_results: BTreeMap<IntentId, IntentCompletionPayload>,
    activity_responder: Option<ActivityResponderFn>,
    shortcut_responder: Option<ShortcutResponderFn>,
    inbox: Option<AgentInbox>,
    owner_run_id: String,
}

/// Shared runtime handle coordinating Android Intents, broadcasts, and iOS Shortcuts.
///
/// Manages dynamic `BroadcastReceiver` subscriptions (`evt_*`), iOS Live Activities, and bidirectional `AiIntentEnvelope` replies (`int_*`) with [`AgentInbox`].
#[derive(Clone)]
pub struct MobileIntentRuntimeHandle {
    inner: Arc<Mutex<MobileIntentRuntimeState>>,
    next_seq: Arc<AtomicU64>,
    clock: Arc<dyn crate::tools::Clock>,
}

impl std::fmt::Debug for MobileIntentRuntimeHandle {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let mut s = f.debug_struct("MobileIntentRuntimeHandle");
        match self.inner.try_lock() {
            Ok(guard) => {
                s.field("owner_run_id", &guard.owner_run_id)
                    .field("has_inbox", &guard.inbox.is_some());
            }
            Err(std::sync::TryLockError::Poisoned(poisoned)) => {
                let guard = poisoned.into_inner();
                s.field("owner_run_id", &guard.owner_run_id)
                    .field("has_inbox", &guard.inbox.is_some());
            }
            Err(std::sync::TryLockError::WouldBlock) => {
                s.field("state", &"<locked>");
            }
        }
        s.finish_non_exhaustive()
    }
}

impl Default for MobileIntentRuntimeHandle {
    fn default() -> Self {
        Self::new()
    }
}

mod device_intents_tail;
pub(crate) use device_intents_tail::replay_taint_if_flagged;

fn has_ascii_control_chars(value: &str) -> bool {
    value.bytes().any(|b| b < 0x20 || b == 0x7f)
}

fn targets_self_package(value: &str) -> bool {
    let lower = value.trim().to_ascii_lowercase();
    lower == SELF_ANDROID_PACKAGE_NAME
        || lower.starts_with(&format!("{SELF_ANDROID_PACKAGE_NAME}."))
        || lower.starts_with(&format!("{SELF_ANDROID_PACKAGE_NAME}/"))
        || lower.contains(&format!("://{SELF_ANDROID_PACKAGE_NAME}"))
        || lower.contains(&format!(":{SELF_ANDROID_PACKAGE_NAME}"))
}

fn extract_uri_scheme(uri: &str) -> Option<String> {
    let (scheme, rest) = uri.split_once(':')?;
    let valid_scheme = !scheme.is_empty()
        && scheme
            .chars()
            .next()
            .is_some_and(|c| c.is_ascii_alphabetic())
        && scheme
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '+' | '-' | '.'));
    if valid_scheme && !rest.trim().is_empty() {
        Some(scheme.to_ascii_lowercase())
    } else {
        None
    }
}

fn deny_android_intent(reason: impl Into<String>) -> ToolError {
    ToolError::PermissionDenied {
        name: ToolName::new(TOOL_NAME_ANDROID_INTENT),
        permission: Permission::WriteLocal,
        reason: reason.into(),
    }
}

fn validate_android_intent_data_uri(raw_uri: &str) -> Result<(), ToolError> {
    if has_ascii_control_chars(raw_uri) {
        return Err(ToolError::InvalidArgs {
            name: ToolName::new(TOOL_NAME_ANDROID_INTENT),
            reason: "android_intent data_uri must not contain control characters".to_owned(),
        });
    }
    let Some(scheme) = extract_uri_scheme(raw_uri) else {
        return Err(ToolError::InvalidArgs {
            name: ToolName::new(TOOL_NAME_ANDROID_INTENT),
            reason: format!("invalid or missing URI scheme in data_uri '{raw_uri}'"),
        });
    };
    if DENIED_INTENT_URI_SCHEMES.contains(&scheme.as_str()) {
        return Err(deny_android_intent(format!(
            "URI scheme '{scheme}:' is blocked in android_intent data_uri"
        )));
    }
    if !ALLOWED_ANDROID_INTENT_URI_SCHEMES.contains(&scheme.as_str()) {
        return Err(deny_android_intent(format!(
            "URI scheme '{scheme}:' is not in the permitted android_intent scheme allowlist"
        )));
    }
    if targets_self_package(raw_uri) {
        return Err(deny_android_intent(format!(
            "data_uri targeting self-package '{SELF_ANDROID_PACKAGE_NAME}' is forbidden"
        )));
    }
    Ok(())
}

/// Validates outbound `android_intent` arguments against the action/scheme allowlist,
/// self-package (`com.ferrislm.app`) denylist, and explicit component restrictions (`P0-5`).
///
/// # Errors
/// Returns [`ToolError::InvalidArgs`] for empty or malformed inputs, or
/// [`ToolError::PermissionDenied`] when an action, URI scheme, target package, or
/// explicit component is blocked by security policy.
pub fn validate_android_intent_args(args: &AndroidIntentArgs) -> Result<(), ToolError> {
    let action = args.action.trim();
    if action.is_empty() || has_ascii_control_chars(action) {
        return Err(ToolError::InvalidArgs {
            name: ToolName::new(TOOL_NAME_ANDROID_INTENT),
            reason: "android_intent action must be non-empty without control characters".to_owned(),
        });
    }

    if let Some(pkg) = args.package_name.as_deref().map(str::trim)
        && !pkg.is_empty()
    {
        if has_ascii_control_chars(pkg) {
            return Err(ToolError::InvalidArgs {
                name: ToolName::new(TOOL_NAME_ANDROID_INTENT),
                reason: "android_intent package_name must not contain control characters"
                    .to_owned(),
            });
        }
        if targets_self_package(pkg) {
            return Err(deny_android_intent(format!(
                "targeting self-package '{SELF_ANDROID_PACKAGE_NAME}' is forbidden"
            )));
        }
    }

    if let Some(comp) = args.component_name.as_deref().map(str::trim)
        && !comp.is_empty()
    {
        if has_ascii_control_chars(comp) {
            return Err(ToolError::InvalidArgs {
                name: ToolName::new(TOOL_NAME_ANDROID_INTENT),
                reason: "android_intent component_name must not contain control characters"
                    .to_owned(),
            });
        }
        let explicitly_allowed = ALLOWED_EXPLICIT_ANDROID_COMPONENTS
            .iter()
            .any(|allowed| allowed.eq_ignore_ascii_case(comp));
        if comp.starts_with('.') || targets_self_package(comp) || !explicitly_allowed {
            return Err(deny_android_intent(format!(
                "explicit Android component '{comp}' is blocked by internal component policy"
            )));
        }
    }

    let action_upper = action.to_ascii_uppercase();
    if DENIED_ANDROID_INTENT_ACTIONS
        .iter()
        .any(|denied| denied.eq_ignore_ascii_case(action))
        || action_upper.contains("UNINSTALL")
        || std::path::Path::new(&action_upper)
            .extension()
            .is_some_and(|ext| ext.eq_ignore_ascii_case("CALL"))
    {
        return Err(deny_android_intent(format!(
            "Android intent action '{action}' is blocked by security policy"
        )));
    }

    if args.mode != AndroidDeliveryMode::QueryHandlers {
        let allowed_action = ALLOWED_ANDROID_INTENT_ACTIONS
            .iter()
            .any(|allowed| allowed.eq_ignore_ascii_case(action))
            || (args.mode == AndroidDeliveryMode::SendBroadcast
                && action.starts_with(SELF_ACTION_BROADCAST_PREFIX));
        if !allowed_action {
            return Err(deny_android_intent(format!(
                "Android intent action '{action}' is not in the permitted action allowlist"
            )));
        }
    }

    if let Some(raw_uri) = args.data_uri.as_deref().map(str::trim)
        && !raw_uri.is_empty()
    {
        validate_android_intent_data_uri(raw_uri)?;
    }

    Ok(())
}

pub use super::device_intents_tools::{
    AiIntentReplyTool, AndroidBroadcastSubscribeTool, AndroidIntentTool, IosLiveActivityTool,
    IosShortcutTool, MOBILE_PYTHON_METHOD_ALIASES, MobileEventsPollTool,
    resolve_mobile_python_helper,
};
