#![forbid(unsafe_code)]
//! Host device bridge FFI interface and policy routing (`L71.D.2`, `docs/agent/mobile_and_system_tools.md` §3.2).

use std::sync::Arc;

pub use flm_agent::tools::device::{
    CalendarEventDto, CalendarQueryRequest, ContactEntryDto, ContactsSearchRequest,
    CreateCalendarEventRequest, DeviceBridgeError, DeviceInfoDto, DeviceLocationDto,
    DeviceStatusDto, ExternalIntentSpec, HealthQueryRequest, HealthSummaryDto, HostDeviceBridge,
    ImageSourceSpec, IntentExecutionResult, ModelRoutingDecision, OcrExtractionResult,
};
#[flutter_rust_bridge::frb(ignore)]
pub use flm_agent::tools::device_host_bridge::PendingContactCreate;
#[flutter_rust_bridge::frb(ignore)]
pub use flm_chat::os_system_backend::{
    OsPromptRequestId, OsSystemChatRequest, OsSystemStreamEvent,
};
use flm_chat::{ChatError, TurnDeviceEvaluation};
#[flutter_rust_bridge::frb(ignore)]
pub use flm_train::{OsLocalModelRuntimeKind, OsModelAvailability, OsTeacherCompletion};

use crate::state::{get_app, run_boundary_sync};

/// FFI container wrapping an [`HostDeviceBridge`] implementation.
#[derive(Clone)]
pub struct FfiHostDeviceBridge {
    inner: Arc<dyn HostDeviceBridge>,
}

impl std::fmt::Debug for FfiHostDeviceBridge {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FfiHostDeviceBridge")
            .finish_non_exhaustive()
    }
}

impl FfiHostDeviceBridge {
    /// Creates a new FFI bridge wrapper around an [`HostDeviceBridge`].
    #[must_use]
    pub fn new(bridge: Arc<dyn HostDeviceBridge>) -> Self {
        Self { inner: bridge }
    }

    /// Accesses the underlying [`HostDeviceBridge`] handle.
    #[must_use]
    pub fn into_inner(self) -> Arc<dyn HostDeviceBridge> {
        self.inner
    }
}

impl HostDeviceBridge for FfiHostDeviceBridge {
    fn query_calendar(
        &self,
        req: &CalendarQueryRequest,
    ) -> Result<Vec<CalendarEventDto>, DeviceBridgeError> {
        self.inner.query_calendar(req)
    }

    fn create_calendar_event(
        &self,
        req: &CreateCalendarEventRequest,
    ) -> Result<CalendarEventDto, DeviceBridgeError> {
        self.inner.create_calendar_event(req)
    }

    fn search_contacts(
        &self,
        req: &ContactsSearchRequest,
    ) -> Result<Vec<ContactEntryDto>, DeviceBridgeError> {
        self.inner.search_contacts(req)
    }

    fn create_contact(
        &self,
        req: &PendingContactCreate,
    ) -> Result<ContactEntryDto, DeviceBridgeError> {
        self.inner.create_contact(req)
    }

    fn query_location_and_motion(
        &self,
        include_reverse_geocode: bool,
    ) -> Result<DeviceLocationDto, DeviceBridgeError> {
        self.inner
            .query_location_and_motion(include_reverse_geocode)
    }

    fn extract_ocr_text(
        &self,
        image_source: &ImageSourceSpec,
    ) -> Result<OcrExtractionResult, DeviceBridgeError> {
        self.inner.extract_ocr_text(image_source)
    }

    fn probe_device_info(&self) -> Result<DeviceInfoDto, DeviceBridgeError> {
        self.inner.probe_device_info()
    }

    fn probe_device_status(&self) -> Result<DeviceStatusDto, DeviceBridgeError> {
        self.inner.probe_device_status()
    }

    fn launch_external_intent(
        &self,
        intent: &ExternalIntentSpec,
    ) -> Result<IntentExecutionResult, DeviceBridgeError> {
        self.inner.launch_external_intent(intent)
    }

    fn query_health_summary(
        &self,
        req: &HealthQueryRequest,
    ) -> Result<HealthSummaryDto, DeviceBridgeError> {
        self.inner.query_health_summary(req)
    }
}

/// Registers a [`HostDeviceBridge`] on the active [`flm_chat::ChatApp`], registering
/// all 8 system tools (`calendar_query`, `calendar_create`, `contacts_search`,
/// `device_location`, `device_status`, `media_ocr`, `external_intent`, `health_summary`).
///
/// # Errors
/// Returns [`ChatError`] if the app is uninitialized or registration fails.
#[flutter_rust_bridge::frb(ignore)]
pub fn register_host_device_bridge(bridge: Arc<dyn HostDeviceBridge>) -> Result<(), ChatError> {
    run_boundary_sync(|| {
        let app = get_app()?;
        app.register_host_device_bridge(bridge)
    })
}

/// Registers an [`FfiHostDeviceBridge`] on the active [`flm_chat::ChatApp`].
///
/// # Errors
/// Returns [`ChatError`] if the app is uninitialized or registration fails.
#[flutter_rust_bridge::frb(ignore)]
pub fn register_ffi_host_device_bridge(bridge: FfiHostDeviceBridge) -> Result<(), ChatError> {
    register_host_device_bridge(bridge.into_inner())
}

/// Evaluates real-time device battery/thermal status and motion sensors for the requested model.
///
/// # Errors
/// Returns [`ChatError`] if the app is uninitialized.
#[flutter_rust_bridge::frb(ignore)]
pub fn evaluate_turn_device_policy(
    requested_model: &str,
) -> Result<Option<TurnDeviceEvaluation>, ChatError> {
    run_boundary_sync(|| {
        let app = get_app()?;
        Ok(app.evaluate_turn_device_policy(requested_model))
    })
}

/// Accesses the most recently evaluated [`ModelRoutingDecision`], if any.
///
/// # Errors
/// Returns [`ChatError`] if the app is uninitialized.
#[flutter_rust_bridge::frb(ignore)]
pub fn active_device_routing() -> Result<Option<ModelRoutingDecision>, ChatError> {
    run_boundary_sync(|| {
        let app = get_app()?;
        Ok(app.active_device_routing())
    })
}

/// Returns whether auto-TTS was enabled for the current device motion state.
///
/// # Errors
/// Returns [`ChatError`] if the app is uninitialized.
#[flutter_rust_bridge::frb(ignore)]
pub fn is_auto_tts_enabled() -> Result<bool, ChatError> {
    run_boundary_sync(|| {
        let app = get_app()?;
        Ok(app.is_auto_tts_enabled())
    })
}

/// Attaches the shared [`flm_agent::SystemHostDeviceBridge`] to the active [`flm_chat::ChatApp`]
/// so mobile and desktop device tools are live immediately (`L85.D.1`).
///
/// # Errors
/// Returns [`ChatError`] if the app is uninitialized.
#[flutter_rust_bridge::frb(ignore)]
pub fn attach_system_host_device_bridge() -> Result<(), ChatError> {
    let bridge: Arc<dyn HostDeviceBridge> = Arc::new(flm_agent::SystemHostDeviceBridge::shared());
    register_host_device_bridge(bridge)
}

/// Pushes a live [`DeviceInfoDto`] snapshot from mobile (`FlutterHostDeviceBridge`) into
/// [`flm_agent::SystemHostDeviceBridge::shared`].
#[flutter_rust_bridge::frb(ignore)]
pub fn sync_host_device_info(info: DeviceInfoDto) {
    flm_agent::SystemHostDeviceBridge::shared().set_device_info(info);
}

/// Pushes a live [`DeviceStatusDto`] snapshot from mobile (`FlutterHostDeviceBridge`) into
/// [`flm_agent::SystemHostDeviceBridge::shared`].
#[flutter_rust_bridge::frb(ignore)]
pub fn sync_host_device_status(status: DeviceStatusDto) {
    flm_agent::SystemHostDeviceBridge::shared().set_device_status(status);
}

/// Pushes a live [`DeviceLocationDto`] snapshot from mobile (`FlutterHostDeviceBridge`) into
/// [`flm_agent::SystemHostDeviceBridge::shared`].
#[flutter_rust_bridge::frb(ignore)]
pub fn sync_host_device_location(location: DeviceLocationDto) {
    flm_agent::SystemHostDeviceBridge::shared().set_device_location(location);
}

/// Replaces the synced calendar events in [`flm_agent::SystemHostDeviceBridge::shared`].
#[flutter_rust_bridge::frb(ignore)]
pub fn sync_host_calendar_events(events: Vec<CalendarEventDto>) {
    flm_agent::SystemHostDeviceBridge::shared().set_calendar_events(events);
}

/// Replaces the synced contacts in [`flm_agent::SystemHostDeviceBridge::shared`].
#[flutter_rust_bridge::frb(ignore)]
pub fn sync_host_contacts(contacts: Vec<ContactEntryDto>) {
    flm_agent::SystemHostDeviceBridge::shared().set_contacts(contacts);
}

/// Updates the synced health summary in [`flm_agent::SystemHostDeviceBridge::shared`].
#[flutter_rust_bridge::frb(ignore)]
pub fn sync_host_health_summary(summary: HealthSummaryDto) {
    flm_agent::SystemHostDeviceBridge::shared().set_health_summary(summary);
}

/// Records a hardware NPU/ANE OCR result in [`flm_agent::SystemHostDeviceBridge::shared`].
#[flutter_rust_bridge::frb(ignore)]
pub fn sync_host_ocr_result(path_or_uri: String, result: OcrExtractionResult) {
    flm_agent::SystemHostDeviceBridge::shared().set_ocr_result(path_or_uri, result);
}

/// Drains all newly created calendar events queued by the agent so the Flutter host can flush them
/// to Android `CalendarContract` or iOS/macOS `EventKit`.
#[flutter_rust_bridge::frb(ignore)]
#[must_use]
pub fn drain_created_calendar_events() -> Vec<CalendarEventDto> {
    flm_agent::SystemHostDeviceBridge::shared().drain_created_calendar_events()
}

/// Drains all newly created contacts queued by `contacts_create` for host OS flush (`P1-1`).
#[flutter_rust_bridge::frb(ignore)]
#[must_use]
pub fn drain_created_contacts() -> Vec<PendingContactCreate> {
    flm_agent::SystemHostDeviceBridge::shared().drain_created_contacts()
}

/// Drains all pending [`ExternalIntentSpec`] URIs (`mailto:`, `tel:`, `sms:`, `maps:`, `https://`)
/// queued by the agent so the Flutter host can launch them via `MethodChannel`.
#[flutter_rust_bridge::frb(ignore)]
#[must_use]
pub fn drain_launched_external_intents() -> Vec<ExternalIntentSpec> {
    flm_agent::SystemHostDeviceBridge::shared().drain_launched_intents()
}

#[flutter_rust_bridge::frb(ignore)]
pub use crate::api::scripts_wakeups::has_pending_host_device_side_effects;

/// Pushes an external OS broadcast event (from Android `BroadcastReceiver` or iOS system notifications)
/// into [`flm_agent::tools::MobileIntentRuntimeHandle::shared`], returning the number of matched subscriptions.
#[flutter_rust_bridge::frb(ignore)]
pub fn push_os_broadcast_event(
    action: &str,
    sender_package: Option<String>,
    data_uri: Option<String>,
    extras: std::collections::BTreeMap<String, flm_agent::tools::IntentExtraValue>,
) -> usize {
    let handle = flm_agent::tools::MobileIntentRuntimeHandle::shared();
    handle.emit_broadcast(
        action,
        sender_package,
        data_uri,
        extras,
        handle.current_now_ms(),
    )
}

/// Pushes an inbound OS AI Intent (`ACTION_PROCESS_TEXT`, `ACTION_SEND`, `com.ferrislm.action.AI_INTENT`,
/// or iOS Shortcut / Action Button payload) into [`flm_agent::tools::MobileIntentRuntimeHandle::shared`].
#[flutter_rust_bridge::frb(ignore)]
pub fn push_inbound_ai_intent(
    kind: flm_agent::tools::AiIntentKind,
    source_package: Option<String>,
    instruction: Option<String>,
    selected_text: Option<String>,
    shared_uris: Vec<String>,
    extras: std::collections::BTreeMap<String, flm_agent::tools::IntentExtraValue>,
    expects_reply: bool,
) -> flm_agent::tools::AiIntentEnvelope {
    flm_agent::tools::MobileIntentRuntimeHandle::shared().receive_ai_intent(
        kind,
        source_package,
        (instruction, selected_text),
        shared_uris,
        extras,
        expects_reply,
    )
}

const fn map_train_runtime_kind_to_preset(
    kind: OsLocalModelRuntimeKind,
) -> flm_config::OsSystemProviderPreset {
    match kind {
        OsLocalModelRuntimeKind::IosFoundationModels
        | OsLocalModelRuntimeKind::CustomHostBridge => {
            flm_config::OsSystemProviderPreset::AppleFoundationModelsIos
        }
        OsLocalModelRuntimeKind::MacosFoundationModels => {
            flm_config::OsSystemProviderPreset::AppleFoundationModelsMacos
        }
        OsLocalModelRuntimeKind::AndroidAiCoreGeminiNano => {
            flm_config::OsSystemProviderPreset::AndroidAiCoreGeminiNano
        }
        OsLocalModelRuntimeKind::WebBuiltInPromptApi => {
            flm_config::OsSystemProviderPreset::WebBuiltInPromptApi
        }
    }
}

/// Synchronizes the live [`flm_train::OsModelAvailability`] reported by `HostDeviceBridgePlugin`
/// (`iOS FoundationModels` / `Android AICore` / `macOS` / `Web`) into both
/// [`flm_train::SharedOsLocalModelBridge::shared`] (for training/distillation) and
/// [`flm_chat::global_os_system_runtime_registry`] (for first-class model catalogue & chat inference).
#[flutter_rust_bridge::frb(ignore)]
pub fn sync_os_local_model_availability(availability: OsModelAvailability) {
    let (preset, chat_status) = match &availability {
        OsModelAvailability::Available {
            runtime_kind,
            model_id,
            max_context_tokens,
            ..
        } => (
            map_train_runtime_kind_to_preset(*runtime_kind),
            flm_chat::OsSystemRuntimeStatus::Ready {
                system_model_id: model_id.clone(),
                context_window_tokens: u32::try_from(*max_context_tokens).unwrap_or(4_096),
            },
        ),
        OsModelAvailability::Unavailable {
            runtime_kind,
            reason,
            detail,
        } => {
            let status = if *reason == flm_train::OsModelUnavailableReason::ModelAssetsNotDownloaded
            {
                flm_chat::OsSystemRuntimeStatus::Downloading {
                    detail: detail.clone(),
                }
            } else {
                flm_chat::OsSystemRuntimeStatus::Unavailable {
                    reason: reason.as_str().to_owned(),
                    detail: detail.clone(),
                }
            };
            (map_train_runtime_kind_to_preset(*runtime_kind), status)
        }
    };
    let registry = flm_chat::global_os_system_runtime_registry();
    registry.set_status(preset, chat_status);
    registry.enable_host_bridge_polling();
    flm_train::SharedOsLocalModelBridge::shared().set_availability(availability);
}

/// Returns the current [`flm_train::OsModelAvailability`] from [`flm_train::SharedOsLocalModelBridge::shared`].
#[flutter_rust_bridge::frb(ignore)]
#[must_use]
pub fn probe_os_local_model_availability() -> OsModelAvailability {
    use flm_train::OsLocalModelBridge as _;
    flm_train::SharedOsLocalModelBridge::shared().probe_availability()
}

/// Submits a completion returned by the native OS runtime (`LanguageModelSession` on iOS or `AICore` on Android)
/// into [`flm_train::SharedOsLocalModelBridge::shared`] and [`flm_chat::global_os_system_runtime_registry`].
#[flutter_rust_bridge::frb(ignore)]
pub fn submit_os_local_model_completion(completion: OsTeacherCompletion) {
    let preset = map_train_runtime_kind_to_preset(completion.runtime_kind);
    flm_chat::global_os_system_runtime_registry()
        .set_bridged_response(preset, completion.completion_text.clone());
    flm_train::SharedOsLocalModelBridge::shared().submit_completion(completion);
}

/// Clears all staged completions in [`flm_train::SharedOsLocalModelBridge::shared`].
#[flutter_rust_bridge::frb(ignore)]
pub fn clear_os_local_model_completions() {
    flm_train::SharedOsLocalModelBridge::shared().clear_staged_completions();
}

/// Atomically claims and returns all undispatched pending [`OsSystemChatRequest`]s
/// from [`flm_chat::os_system_backend::global_os_system_runtime_registry`].
#[flutter_rust_bridge::frb(ignore)]
#[must_use]
pub fn poll_pending_os_model_requests() -> Vec<OsSystemChatRequest> {
    flm_chat::os_system_backend::global_os_system_runtime_registry().claim_pending_requests()
}

/// Applies a correlated [`OsSystemStreamEvent`] (`Delta`, `Complete`, or `Error`)
/// from the host platform bridge (`HostDeviceBridgePlugin` or `window.ai.languageModel`)
/// into [`flm_chat::os_system_backend::global_os_system_runtime_registry`].
///
/// # Errors
/// Returns an error string if no active OS streaming request matches the event's `request_id`.
#[flutter_rust_bridge::frb(ignore)]
pub fn ingest_os_model_stream_event(
    event: OsSystemStreamEvent,
) -> Result<OsPromptRequestId, String> {
    let req_id = match &event {
        OsSystemStreamEvent::Delta { request_id, .. }
        | OsSystemStreamEvent::Complete { request_id, .. }
        | OsSystemStreamEvent::Error { request_id, .. } => request_id.clone(),
    };
    if !flm_chat::os_system_backend::global_os_system_runtime_registry().apply_stream_event(event) {
        return Err(format!(
            "no active OS streaming request found for request_id '{req_id}'"
        ));
    }
    Ok(req_id)
}

/// JSON-serialized host device bridge RPC request tunneled over FFI (`L139.A.5`).
#[flutter_rust_bridge::frb(ignore)]
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum DeviceBridgeRpcRequest {
    /// Attach the shared [`flm_agent::SystemHostDeviceBridge`] to the active [`flm_chat::ChatApp`].
    AttachSystemHostDeviceBridge,
    /// Synchronize [`DeviceInfoDto`].
    SyncHostDeviceInfo {
        /// Device hardware/OS/display snapshot.
        info: DeviceInfoDto,
    },
    /// Synchronize [`DeviceStatusDto`].
    SyncHostDeviceStatus {
        /// Device status snapshot.
        status: DeviceStatusDto,
    },
    /// Synchronize [`DeviceLocationDto`].
    SyncHostDeviceLocation {
        /// Device location snapshot.
        location: DeviceLocationDto,
    },
    /// Synchronize calendar events.
    SyncHostCalendarEvents {
        /// Calendar events.
        events: Vec<CalendarEventDto>,
    },
    /// Synchronize address book contacts.
    SyncHostContacts {
        /// Contact entries.
        contacts: Vec<ContactEntryDto>,
    },
    /// Synchronize health summary.
    SyncHostHealthSummary {
        /// Health summary.
        summary: HealthSummaryDto,
    },
    /// Record an OCR extraction result.
    SyncHostOcrResult {
        /// Image path or URI.
        path_or_uri: String,
        /// OCR extraction result.
        result: OcrExtractionResult,
    },
    /// Drain pending agent-created calendar events.
    DrainCreatedCalendarEvents,
    /// Drain pending agent-created contacts (`contacts_create`).
    DrainCreatedContacts,
    /// Drain pending agent-launched external intents.
    DrainLaunchedExternalIntents,
    /// Replace synced installed OS intent handlers discovered via `PackageManager`.
    SyncInstalledIntentHandlers {
        /// Discovered native intent handlers.
        handlers: Vec<flm_agent::tools::ResolvedIntentHandlerDto>,
    },
    /// Drain pending outbound Android intent dispatches (`start_activity`, `send_broadcast`, `start_activity_for_result`).
    DrainPendingAndroidIntents,
    /// Complete a pending `StartActivityForResult` handle (`int_*`) with the native host result.
    CompleteAndroidIntentResult {
        /// Pending Rust [`flm_agent::IntentId`] returned from `drain_pending_android_intents`.
        intent_id: flm_agent::IntentId,
        /// Resolved handler package or component identifier.
        resolved_handler: String,
        /// Android activity result code (`-1` = `RESULT_OK`, `0` = `RESULT_CANCELED`).
        result_code: i32,
        /// Optional result data URI.
        #[serde(default)]
        data_uri: Option<String>,
        /// Optional structured result extras.
        #[serde(default)]
        extras: std::collections::BTreeMap<String, flm_agent::tools::IntentExtraValue>,
        /// Whether the result originated from an external untrusted source.
        #[serde(default)]
        tainted: bool,
    },
    /// Drain pending outbound Android `BroadcastReceiver` subscriptions.
    DrainPendingBroadcastSubscriptions,
    /// Drain pending outbound AI intent replies (`Activity.setResult`).
    DrainPendingAiIntentReplies,
    /// Drain pending outbound Apple Shortcut (`ios_shortcut` / macOS `shortcuts`) dispatches.
    DrainPendingIosShortcuts,
    /// Drain pending outbound iOS Live Activity (`ActivityKit`) updates.
    DrainPendingIosLiveActivities,
    /// Push an external OS broadcast event into [`flm_agent::tools::MobileIntentRuntimeHandle::shared`].
    PushOsBroadcastEvent {
        /// Broadcast action identifier (`android.intent.action.BATTERY_LOW`, etc.).
        action: String,
        /// Optional sender package name.
        #[serde(default)]
        sender_package: Option<String>,
        /// Optional data URI.
        #[serde(default)]
        data_uri: Option<String>,
        /// Optional structured extras map.
        #[serde(default)]
        extras: std::collections::BTreeMap<String, flm_agent::tools::IntentExtraValue>,
    },
    /// Push an inbound OS AI Intent into [`flm_agent::tools::MobileIntentRuntimeHandle::shared`].
    PushInboundAiIntent {
        /// Optional original native OS plugin intent identifier for outbound reply correlation.
        #[serde(default)]
        native_intent_id: Option<String>,
        /// AI intent category.
        kind: flm_agent::tools::AiIntentKind,
        /// Optional source package name or bundle ID.
        #[serde(default)]
        source_package: Option<String>,
        /// Optional user or automation instruction prompt.
        #[serde(default)]
        instruction: Option<String>,
        /// Optional selected text payload.
        #[serde(default)]
        selected_text: Option<String>,
        /// Shared file or content URIs.
        #[serde(default)]
        shared_uris: Vec<String>,
        /// Additional structured extras.
        #[serde(default)]
        extras: std::collections::BTreeMap<String, flm_agent::tools::IntentExtraValue>,
        /// Whether the caller expects a reply via `ai_intent_reply`.
        #[serde(default)]
        expects_reply: bool,
    },
    /// Synchronize [`flm_train::OsModelAvailability`] into `SharedOsLocalModelBridge` and `global_os_system_runtime_registry`.
    SyncOsLocalModelAvailability {
        /// Probed OS local model availability.
        availability: OsModelAvailability,
    },
    /// Probe the current [`flm_train::OsModelAvailability`] from `SharedOsLocalModelBridge`.
    ProbeOsLocalModelAvailability,
    /// Submit a completion returned by the native OS runtime (`LanguageModelSession` / `AICore`).
    SubmitOsLocalModelCompletion {
        /// Completion record.
        completion: OsTeacherCompletion,
    },
    /// Clear all staged completions in `SharedOsLocalModelBridge`.
    ClearOsLocalModelCompletions,
    /// Poll all currently pending [`OsSystemChatRequest`]s awaiting native OS NPU execution.
    PollPendingOsModelRequests,
    /// Ingest a correlated streaming event (`Delta`, `Complete`, or `Error`) from the native OS model runtime.
    IngestOsModelStreamEvent {
        /// Correlated streaming event.
        event: OsSystemStreamEvent,
    },
    /// Query sorted loopback ports of active workspace HTTP servers (`http.server` / preview).
    ActiveWorkspaceServers,
    /// Stop all active workspace HTTP servers (`WebViewSessionRegistry`).
    StopAllWorkspaceServers,
}

#[derive(serde::Serialize)]
struct WorkspaceServersWireResponse {
    ok: bool,
    ports: Vec<u16>,
}

#[derive(serde::Serialize)]
struct WorkspaceServersStoppedWireResponse {
    ok: bool,
    stopped_count: usize,
}

#[derive(serde::Serialize)]
struct BroadcastMatchedWireResponse {
    ok: bool,
    matched_subscriptions: usize,
    count: usize,
}

#[derive(serde::Serialize)]
struct StreamEventAppliedWireResponse<'a> {
    ok: bool,
    applied: bool,
    request_id: &'a str,
}

#[derive(serde::Serialize)]
struct StreamEventErrorWireResponse {
    ok: bool,
    applied: bool,
    error: String,
}

#[derive(serde::Serialize)]
struct BridgeAttachedWireResponse {
    ok: bool,
    attached: bool,
}

fn dispatch_intent_or_os_model_rpc(req: DeviceBridgeRpcRequest) -> Result<String, String> {
    match req {
        DeviceBridgeRpcRequest::SyncInstalledIntentHandlers { handlers } => {
            flm_agent::tools::MobileIntentRuntimeHandle::shared().set_installed_handlers(handlers);
            Ok("{\"ok\":true}".to_owned())
        }
        DeviceBridgeRpcRequest::DrainPendingAndroidIntents => {
            let drained = flm_agent::tools::MobileIntentRuntimeHandle::shared()
                .drain_pending_android_intents();
            serde_json::to_string(&drained).map_err(|err| err.to_string())
        }
        DeviceBridgeRpcRequest::CompleteAndroidIntentResult {
            intent_id,
            resolved_handler,
            result_code,
            data_uri,
            extras,
            tainted,
        } => {
            flm_agent::tools::MobileIntentRuntimeHandle::shared().complete_intent_result(
                intent_id,
                flm_agent::tools::IntentCompletionPayload {
                    resolved_handler,
                    result_code,
                    data_uri,
                    extras,
                    tainted,
                },
            );
            Ok("{\"ok\":true}".to_owned())
        }
        DeviceBridgeRpcRequest::DrainPendingBroadcastSubscriptions => {
            let drained = flm_agent::tools::MobileIntentRuntimeHandle::shared()
                .drain_pending_broadcast_subscriptions();
            serde_json::to_string(&drained).map_err(|err| err.to_string())
        }
        DeviceBridgeRpcRequest::DrainPendingAiIntentReplies => {
            let drained = flm_agent::tools::MobileIntentRuntimeHandle::shared()
                .drain_pending_ai_intent_replies();
            serde_json::to_string(&drained).map_err(|err| err.to_string())
        }
        DeviceBridgeRpcRequest::DrainPendingIosShortcuts => {
            let drained =
                flm_agent::tools::MobileIntentRuntimeHandle::shared().drain_pending_ios_shortcuts();
            serde_json::to_string(&drained).map_err(|err| err.to_string())
        }
        DeviceBridgeRpcRequest::DrainPendingIosLiveActivities => {
            let drained = flm_agent::tools::MobileIntentRuntimeHandle::shared()
                .drain_pending_ios_live_activities();
            serde_json::to_string(&drained).map_err(|err| err.to_string())
        }
        DeviceBridgeRpcRequest::PushOsBroadcastEvent {
            action,
            sender_package,
            data_uri,
            extras,
        } => {
            let matched = push_os_broadcast_event(&action, sender_package, data_uri, extras);
            serde_json::to_string(&BroadcastMatchedWireResponse {
                ok: true,
                matched_subscriptions: matched,
                count: matched,
            })
            .map_err(|err| err.to_string())
        }
        DeviceBridgeRpcRequest::PushInboundAiIntent {
            native_intent_id,
            kind,
            source_package,
            instruction,
            selected_text,
            shared_uris,
            extras,
            expects_reply,
        } => {
            let envelope = flm_agent::tools::MobileIntentRuntimeHandle::shared()
                .receive_ai_intent_with_native_id(
                    kind,
                    (native_intent_id, source_package),
                    (instruction, selected_text),
                    shared_uris,
                    extras,
                    expects_reply,
                );
            serde_json::to_string(&envelope).map_err(|err| err.to_string())
        }
        DeviceBridgeRpcRequest::SyncOsLocalModelAvailability { availability } => {
            sync_os_local_model_availability(availability);
            Ok("{\"ok\":true}".to_owned())
        }
        DeviceBridgeRpcRequest::ProbeOsLocalModelAvailability => {
            let availability = probe_os_local_model_availability();
            serde_json::to_string(&availability).map_err(|err| err.to_string())
        }
        DeviceBridgeRpcRequest::SubmitOsLocalModelCompletion { completion } => {
            submit_os_local_model_completion(completion);
            Ok("{\"ok\":true}".to_owned())
        }
        DeviceBridgeRpcRequest::ClearOsLocalModelCompletions => {
            clear_os_local_model_completions();
            Ok("{\"ok\":true}".to_owned())
        }
        DeviceBridgeRpcRequest::PollPendingOsModelRequests => {
            let pending: Vec<serde_json::Value> = poll_pending_os_model_requests()
                .iter()
                .map(flm_chat::os_system_backend::OsSystemInferenceBackend::build_native_bridge_payload)
                .collect();
            serde_json::to_string(&pending).map_err(|err| err.to_string())
        }
        DeviceBridgeRpcRequest::IngestOsModelStreamEvent { event } => {
            match ingest_os_model_stream_event(event) {
                Ok(req_id) => serde_json::to_string(&StreamEventAppliedWireResponse {
                    ok: true,
                    applied: true,
                    request_id: req_id.as_str(),
                })
                .map_err(|err| err.to_string()),
                Err(err) => serde_json::to_string(&StreamEventErrorWireResponse {
                    ok: false,
                    applied: false,
                    error: err,
                })
                .map_err(|e| e.to_string()),
            }
        }
        DeviceBridgeRpcRequest::ActiveWorkspaceServers => {
            #[cfg(not(target_arch = "wasm32"))]
            let ports = flm_agent::tools::WebViewSessionRegistry::shared().active_server_ports();
            #[cfg(target_arch = "wasm32")]
            let ports: Vec<u16> = Vec::new();
            serde_json::to_string(&WorkspaceServersWireResponse { ok: true, ports })
                .map_err(|err| err.to_string())
        }
        DeviceBridgeRpcRequest::StopAllWorkspaceServers => {
            #[cfg(not(target_arch = "wasm32"))]
            let stopped_count =
                flm_agent::tools::WebViewSessionRegistry::shared().stop_all_servers();
            #[cfg(target_arch = "wasm32")]
            let stopped_count: usize = 0;
            serde_json::to_string(&WorkspaceServersStoppedWireResponse {
                ok: true,
                stopped_count,
            })
            .map_err(|err| err.to_string())
        }
        DeviceBridgeRpcRequest::AttachSystemHostDeviceBridge
        | DeviceBridgeRpcRequest::SyncHostDeviceInfo { .. }
        | DeviceBridgeRpcRequest::SyncHostDeviceStatus { .. }
        | DeviceBridgeRpcRequest::SyncHostDeviceLocation { .. }
        | DeviceBridgeRpcRequest::SyncHostCalendarEvents { .. }
        | DeviceBridgeRpcRequest::SyncHostContacts { .. }
        | DeviceBridgeRpcRequest::SyncHostHealthSummary { .. }
        | DeviceBridgeRpcRequest::SyncHostOcrResult { .. }
        | DeviceBridgeRpcRequest::DrainCreatedCalendarEvents
        | DeviceBridgeRpcRequest::DrainCreatedContacts
        | DeviceBridgeRpcRequest::DrainLaunchedExternalIntents => {
            Err("unexpected host sync variant in dispatch_intent_or_os_model_rpc".to_owned())
        }
    }
}

/// Executes a [`DeviceBridgeRpcRequest`] encoded as JSON and returns the JSON response (`L139.A.5`).
///
/// # Errors
/// Returns an error string if the request JSON is invalid or serialization fails.
#[flutter_rust_bridge::frb(ignore)]
pub fn handle_device_bridge_rpc_json(payload: &str) -> Result<String, String> {
    let req: DeviceBridgeRpcRequest = serde_json::from_str(payload)
        .map_err(|err| format!("invalid DeviceBridgeRpcRequest: {err}"))?;
    match req {
        DeviceBridgeRpcRequest::AttachSystemHostDeviceBridge => {
            let _shared = flm_agent::SystemHostDeviceBridge::shared();
            let attached = match attach_system_host_device_bridge() {
                Ok(()) => true,
                Err(err) => {
                    tracing::debug!(error = %err, "attach_system_host_device_bridge returned non-fatal error");
                    false
                }
            };
            serde_json::to_string(&BridgeAttachedWireResponse { ok: true, attached })
                .map_err(|err| err.to_string())
        }
        DeviceBridgeRpcRequest::SyncHostDeviceInfo { info } => {
            sync_host_device_info(info);
            Ok("{\"ok\":true}".to_owned())
        }
        DeviceBridgeRpcRequest::SyncHostDeviceStatus { status } => {
            sync_host_device_status(status);
            Ok("{\"ok\":true}".to_owned())
        }
        DeviceBridgeRpcRequest::SyncHostDeviceLocation { location } => {
            sync_host_device_location(location);
            Ok("{\"ok\":true}".to_owned())
        }
        DeviceBridgeRpcRequest::SyncHostCalendarEvents { events } => {
            sync_host_calendar_events(events);
            Ok("{\"ok\":true}".to_owned())
        }
        DeviceBridgeRpcRequest::SyncHostContacts { contacts } => {
            sync_host_contacts(contacts);
            Ok("{\"ok\":true}".to_owned())
        }
        DeviceBridgeRpcRequest::SyncHostHealthSummary { summary } => {
            sync_host_health_summary(summary);
            Ok("{\"ok\":true}".to_owned())
        }
        DeviceBridgeRpcRequest::SyncHostOcrResult {
            path_or_uri,
            result,
        } => {
            sync_host_ocr_result(path_or_uri, result);
            Ok("{\"ok\":true}".to_owned())
        }
        DeviceBridgeRpcRequest::DrainCreatedCalendarEvents => {
            let drained = drain_created_calendar_events();
            serde_json::to_string(&drained).map_err(|err| err.to_string())
        }
        DeviceBridgeRpcRequest::DrainCreatedContacts => {
            let drained = drain_created_contacts();
            serde_json::to_string(&drained).map_err(|err| err.to_string())
        }
        DeviceBridgeRpcRequest::DrainLaunchedExternalIntents => {
            let drained = drain_launched_external_intents();
            serde_json::to_string(&drained).map_err(|err| err.to_string())
        }
        other => dispatch_intent_or_os_model_rpc(other),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn test_os_model_pending_requests_and_stream_event_rpc_roundtrip() {
        let sync_json = serde_json::json!({
            "op": "sync_os_local_model_availability",
            "availability": {
                "status": "available",
                "runtime_kind": "ios_foundation_models",
                "model_id": "apple.foundation-models.system-default",
                "max_context_tokens": 4096,
                "supports_guided_json": true
            }
        })
        .to_string();
        let sync_resp = handle_device_bridge_rpc_json(&sync_json)
            .expect("sync_os_local_model_availability RPC must succeed");
        assert!(sync_resp.contains("\"ok\":true"));

        let registry = flm_chat::os_system_backend::global_os_system_runtime_registry();
        let req_id = registry.register_pending_request(OsSystemChatRequest {
            request_id: OsPromptRequestId::new("os_req_gate_r_1"),
            preset: flm_config::OsSystemProviderPreset::AppleFoundationModelsIos,
            system_instructions: Some("You are concise.".to_owned()),
            user_prompt: "Hello ANE".to_owned(),
            max_tokens: 64,
            temperature: 0.2,
            response_json_schema: None,
        });
        assert_eq!(req_id.as_str(), "os_req_gate_r_1");

        let poll_resp = handle_device_bridge_rpc_json(r#"{"op":"poll_pending_os_model_requests"}"#)
            .expect("poll_pending_os_model_requests RPC must succeed");
        let polled: Vec<serde_json::Value> =
            serde_json::from_str(&poll_resp).expect("valid JSON array");
        assert!(
            polled
                .iter()
                .any(|item| item["request_id"] == "os_req_gate_r_1"
                    && item["user_prompt"] == "Hello ANE"),
            "expected pending request in poll_pending_os_model_requests: {polled:?}"
        );

        for (event_json, label) in [
            (
                serde_json::json!({
                    "op": "ingest_os_model_stream_event",
                    "event": { "event": "delta", "request_id": "os_req_gate_r_1", "delta": "Hello from " }
                }),
                "ingest delta RPC",
            ),
            (
                serde_json::json!({
                    "op": "ingest_os_model_stream_event",
                    "event": { "event": "complete", "request_id": "os_req_gate_r_1", "final_text": "Hello from FoundationModels!" }
                }),
                "ingest complete RPC",
            ),
        ] {
            let resp: serde_json::Value = serde_json::from_str(
                &handle_device_bridge_rpc_json(&event_json.to_string()).expect(label),
            )
            .expect("valid JSON");
            assert_eq!(resp["ok"], serde_json::Value::Bool(true));
        }
    }

    fn assert_bridge_rpc_ok(req: &DeviceBridgeRpcRequest, label: &str) {
        let payload = serde_json::to_string(req).expect(label);
        let response = handle_device_bridge_rpc_json(&payload).expect(label);
        assert!(response.contains("\"ok\":true"), "{label}: {response}");
    }

    #[tokio::test]
    async fn test_device_info_and_mobile_intent_bridge_rpc_roundtrip() {
        let mut info = DeviceInfoDto::default_desktop();
        info.os_family = "android".to_owned();
        info.os_version = "17".to_owned();
        info.manufacturer = "Google".to_owned();
        info.device_model = "Google Pixel Fold".to_owned();
        info.android_api_level = Some(37);
        info.api_level = Some(37);
        assert_bridge_rpc_ok(
            &DeviceBridgeRpcRequest::SyncHostDeviceInfo { info },
            "sync_host_device_info",
        );

        let probed = flm_agent::SystemHostDeviceBridge::shared()
            .probe_device_info()
            .expect("probe synced device_info");
        assert_eq!(probed.device_model, "Google Pixel Fold");
        assert_eq!(probed.android_api_level, Some(37));

        assert_bridge_rpc_ok(
            &DeviceBridgeRpcRequest::SyncInstalledIntentHandlers {
                handlers: vec![flm_agent::tools::ResolvedIntentHandlerDto {
                    package_name: "com.android.chrome".to_owned(),
                    component_name: "com.google.android.apps.chrome.Main".to_owned(),
                    label: "Chrome".to_owned(),
                    supported_actions: vec!["android.intent.action.VIEW".to_owned()],
                    exported: true,
                }],
            },
            "sync_installed_intent_handlers",
        );

        let shared = flm_agent::tools::MobileIntentRuntimeHandle::shared();
        let query_outcome = shared
            .dispatch_android_intent(flm_agent::tools::AndroidIntentArgs {
                mode: flm_agent::tools::AndroidDeliveryMode::QueryHandlers,
                action: "android.intent.action.VIEW".to_owned(),
                package_name: None,
                component_name: None,
                data_uri: None,
                mime_type: None,
                categories: Vec::new(),
                extras: std::collections::BTreeMap::new(),
                await_timeout_ms: None,
            })
            .await;
        match query_outcome {
            flm_agent::tools::IntentDispatchOutcome::HandlersDiscovered { handlers } => {
                assert!(
                    handlers
                        .iter()
                        .any(|h| h.package_name == "com.android.chrome"),
                    "expected synced Chrome handler, got {handlers:?}"
                );
            }
            other => panic!("expected HandlersDiscovered, got {other:?}"),
        }

        let _sub = shared.subscribe_broadcast(flm_agent::tools::AndroidBroadcastSubscribeArgs {
            actions: vec!["android.intent.action.BATTERY_CHANGED".to_owned()],
            categories: Vec::new(),
            sender_package_filter: None,
            min_interval_ms: Some(500),
        });
        let subs_json =
            handle_device_bridge_rpc_json(r#"{"op":"drain_pending_broadcast_subscriptions"}"#)
                .expect("drain_pending_broadcast_subscriptions");
        let subs: Vec<flm_agent::tools::PendingBroadcastSubscription> =
            serde_json::from_str(&subs_json).expect("decode drained subscriptions");
        assert!(
            subs.iter()
                .any(|s| s.actions == vec!["android.intent.action.BATTERY_CHANGED".to_owned()]),
            "expected queued broadcast subscription, got {subs:?}"
        );

        let _dispatched = shared
            .dispatch_android_intent(flm_agent::tools::AndroidIntentArgs {
                mode: flm_agent::tools::AndroidDeliveryMode::StartActivity,
                action: "android.intent.action.VIEW".to_owned(),
                package_name: Some("com.android.chrome".to_owned()),
                component_name: None,
                data_uri: Some("http://127.0.0.1:8000".to_owned()),
                mime_type: None,
                categories: Vec::new(),
                extras: std::collections::BTreeMap::new(),
                await_timeout_ms: None,
            })
            .await;
        let intents_json =
            handle_device_bridge_rpc_json(r#"{"op":"drain_pending_android_intents"}"#)
                .expect("drain_pending_android_intents");
        let intents: Vec<flm_agent::tools::PendingAndroidIntentDispatch> =
            serde_json::from_str(&intents_json).expect("decode drained intents");
        assert!(
            intents.iter().any(|i| i.intent_id.is_none()
                && i.args.data_uri.as_deref() == Some("http://127.0.0.1:8000")),
            "expected queued start_activity intent, got {intents:?}"
        );

        let waiter_handle = tokio::spawn({
            let shared_clone = shared.clone();
            async move {
                shared_clone
                    .dispatch_android_intent(flm_agent::tools::AndroidIntentArgs {
                        mode: flm_agent::tools::AndroidDeliveryMode::StartActivityForResult,
                        action: "android.intent.action.OPEN_DOCUMENT".to_owned(),
                        package_name: Some("com.android.documentsui".to_owned()),
                        component_name: None,
                        data_uri: None,
                        mime_type: Some("text/plain".to_owned()),
                        categories: Vec::new(),
                        extras: std::collections::BTreeMap::new(),
                        await_timeout_ms: Some(2_000),
                    })
                    .await
            }
        });
        let pending_for_result = loop {
            let raw = handle_device_bridge_rpc_json(r#"{"op":"drain_pending_android_intents"}"#)
                .expect("drain_pending_android_intents for result");
            let drained: Vec<flm_agent::tools::PendingAndroidIntentDispatch> =
                serde_json::from_str(&raw).expect("decode drained result intents");
            if let Some(found) = drained.into_iter().find(|i| {
                i.args.mode == flm_agent::tools::AndroidDeliveryMode::StartActivityForResult
                    && i.args.action == "android.intent.action.OPEN_DOCUMENT"
            }) {
                break found;
            }
            tokio::task::yield_now().await;
        };
        let awaited_id = pending_for_result
            .intent_id
            .expect("StartActivityForResult dispatch must carry intent_id");
        assert_bridge_rpc_ok(
            &DeviceBridgeRpcRequest::CompleteAndroidIntentResult {
                intent_id: awaited_id,
                resolved_handler: "com.android.documentsui".to_owned(),
                result_code: flm_agent::tools::ANDROID_RESULT_OK,
                data_uri: Some("content://picked/doc-1".to_owned()),
                extras: std::collections::BTreeMap::new(),
                tainted: true,
            },
            "complete_android_intent_result",
        );
        match waiter_handle.await.expect("join intent waiter") {
            flm_agent::tools::IntentDispatchOutcome::Completed {
                intent_id,
                result_code,
                data_uri,
                ..
            } => {
                assert_eq!(intent_id, awaited_id);
                assert_eq!(result_code, flm_agent::tools::ANDROID_RESULT_OK);
                assert_eq!(data_uri.as_deref(), Some("content://picked/doc-1"));
            }
            other => panic!("expected Completed outcome, got {other:?}"),
        }

        assert_ai_intent_and_ios_bridge_roundtrip(&shared).await;
    }

    async fn assert_ai_intent_and_ios_bridge_roundtrip(
        shared: &flm_agent::tools::MobileIntentRuntimeHandle,
    ) {
        let inbound_rpc = serde_json::to_string(&DeviceBridgeRpcRequest::PushInboundAiIntent {
            native_intent_id: Some("native_ai_42".to_owned()),
            kind: flm_agent::tools::AiIntentKind::ProcessSelectedText,
            source_package: Some("com.google.android.gm".to_owned()),
            instruction: Some("Summarize".to_owned()),
            selected_text: Some("Draft".to_owned()),
            shared_uris: Vec::new(),
            extras: std::collections::BTreeMap::new(),
            expects_reply: true,
        })
        .expect("serialize push_inbound_ai_intent");
        let inbound_resp =
            handle_device_bridge_rpc_json(&inbound_rpc).expect("push_inbound_ai_intent RPC");
        let envelope: flm_agent::tools::AiIntentEnvelope =
            serde_json::from_str(&inbound_resp).expect("decode inbound envelope");
        assert_eq!(envelope.native_intent_id.as_deref(), Some("native_ai_42"));
        let _reply_res = shared
            .reply_ai_intent(flm_agent::tools::AiIntentReplyArgs {
                intent_id: envelope.intent_id,
                replacement_text: Some("Summary".to_owned()),
                result_extras: std::collections::BTreeMap::new(),
            })
            .expect("reply_ai_intent must succeed");
        let replies_json =
            handle_device_bridge_rpc_json(r#"{"op":"drain_pending_ai_intent_replies"}"#)
                .expect("drain_pending_ai_intent_replies");
        let replies: Vec<flm_agent::tools::PendingAiIntentReply> =
            serde_json::from_str(&replies_json).expect("decode drained replies");
        assert!(
            replies.iter().any(|r| r.intent_id == envelope.intent_id
                && r.native_intent_id.as_deref() == Some("native_ai_42")
                && r.replacement_text.as_deref() == Some("Summary")),
            "expected preserved native_intent_id in reply queue, got {replies:?}"
        );

        let _live = shared.update_live_activity(flm_agent::tools::IosLiveActivityArgs {
            activity_id: "turn_act_1".to_owned(),
            operation: flm_agent::tools::IosLiveActivityOperation::Start,
            title: "Running Python".to_owned(),
            subtitle: Some("Step 2".to_owned()),
            progress: Some(0.5),
            badge_text: Some("50%".to_owned()),
        });
        let live_json =
            handle_device_bridge_rpc_json(r#"{"op":"drain_pending_ios_live_activities"}"#)
                .expect("drain_pending_ios_live_activities");
        let drained_live: Vec<flm_agent::tools::IosLiveActivityArgs> =
            serde_json::from_str(&live_json).expect("decode drained live activities");
        assert!(
            drained_live.iter().any(|a| a.activity_id == "turn_act_1"),
            "expected queued iOS Live Activity, got {drained_live:?}"
        );

        let shortcut_waiter = tokio::spawn({
            let shared_clone = shared.clone();
            async move {
                shared_clone
                    .dispatch_ios_shortcut(flm_agent::tools::IosShortcutArgs {
                        name: "SummarizeClipboard".to_owned(),
                        input: std::collections::BTreeMap::new(),
                        wait_for_output: true,
                        await_timeout_ms: Some(2_000),
                    })
                    .await
            }
        });
        let pending_shortcut = loop {
            let raw = handle_device_bridge_rpc_json(r#"{"op":"drain_pending_ios_shortcuts"}"#)
                .expect("drain_pending_ios_shortcuts");
            let drained: Vec<flm_agent::tools::PendingIosShortcutDispatch> =
                serde_json::from_str(&raw).expect("decode drained shortcuts");
            if let Some(found) = drained
                .into_iter()
                .find(|s| s.args.name == "SummarizeClipboard")
            {
                break found;
            }
            tokio::task::yield_now().await;
        };
        let shortcut_id = pending_shortcut
            .intent_id
            .expect("wait_for_output shortcut must carry intent_id");
        assert_bridge_rpc_ok(
            &DeviceBridgeRpcRequest::CompleteAndroidIntentResult {
                intent_id: shortcut_id,
                resolved_handler: "/usr/bin/shortcuts:SummarizeClipboard".to_owned(),
                result_code: 0,
                data_uri: None,
                extras: std::collections::BTreeMap::new(),
                tainted: false,
            },
            "complete shortcut RPC",
        );
        match shortcut_waiter.await.expect("join shortcut waiter") {
            flm_agent::tools::IntentDispatchOutcome::Completed {
                intent_id,
                result_code,
                ..
            } => {
                assert_eq!(intent_id, shortcut_id);
                assert_eq!(result_code, 0);
            }
            other => panic!("expected Completed shortcut outcome, got {other:?}"),
        }

        assert!(
            flm_agent::tools::device_intents::MOBILE_PYTHON_METHOD_ALIASES
                .iter()
                .any(|&(alias, tool)| alias == "mobile.device_info" && tool == "device_info")
        );
    }
}
