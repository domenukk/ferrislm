#![forbid(unsafe_code)]
//! Unified `ModelRuntimeDescriptor` (`OsSystem` + `LocalWeights` + `CloudApi`) and first-class
//! [`OsSystemInferenceBackend`] (`impl InferenceBackend`) for on-device OS NPU/ANE models.
//!
//! Brings Apple `FoundationModels.framework` (`SystemLanguageModel.default` on iOS/macOS 26+),
//! Google `AICore` (`Gemini Nano` on Android 14+), and `window.ai` into the unified model catalogue
//! and `InferenceBackend` trait alongside `flm-engine` local weight models and cloud API endpoints.

use std::{
    collections::{BTreeMap, VecDeque},
    fmt,
    sync::{
        Arc, Mutex, OnceLock, RwLock,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
};

use flm_agent::backend::TokenEvent;
use flm_config::{
    ModelRuntimeFamily, OsSystemModelEntryConfig, OsSystemProviderPreset, RemoteModelEntryConfig,
};
use serde::{Deserialize, Serialize};
use tokio::sync::Notify;

use crate::catalogue::{ModelEntry, ModelStatus};

mod inference;
pub use inference::OsSystemInferenceBackend;
#[cfg(not(target_arch = "wasm32"))]
pub use inference::build_os_system_catalogue_listing;

static NEXT_OS_PROMPT_REQUEST_SEQ: AtomicU64 = AtomicU64::new(1);

/// Request correlation identifier (`OsPromptRequestId`) for OS NPU inference.
///
/// Pairs an [`OsSystemChatRequest`] with asynchronous streaming callbacks from
/// `FoundationModels.framework`, Android `AICore`, or `window.ai.languageModel`.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct OsPromptRequestId(pub String);

impl OsPromptRequestId {
    /// Creates an [`OsPromptRequestId`] from any string identifier.
    #[must_use]
    pub fn new(id: impl Into<String>) -> Self {
        Self(id.into())
    }

    /// Allocates the next monotonic [`OsPromptRequestId`] for `preset`.
    #[must_use]
    pub fn next_monotonic(preset: OsSystemProviderPreset) -> Self {
        let seq = NEXT_OS_PROMPT_REQUEST_SEQ.fetch_add(1, Ordering::Relaxed);
        Self(format!("os_req_{}_{seq}", preset.system_model_slug()))
    }

    /// Borrows the raw correlation identifier string.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl Default for OsPromptRequestId {
    fn default() -> Self {
        Self::next_monotonic(OsSystemProviderPreset::AppleFoundationModelsIos)
    }
}

impl fmt::Display for OsPromptRequestId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl From<&str> for OsPromptRequestId {
    fn from(value: &str) -> Self {
        Self(value.to_owned())
    }
}

impl From<String> for OsPromptRequestId {
    fn from(value: String) -> Self {
        Self(value)
    }
}

impl AsRef<str> for OsPromptRequestId {
    fn as_ref(&self) -> &str {
        &self.0
    }
}

/// Live readiness state of an out-of-process OS NPU/ANE local model runtime.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum OsSystemRuntimeStatus {
    /// OS system model is ready in the OS NPU/ANE daemon (`modelcatalogd` / `AICore`).
    Ready {
        /// Underlying OS model identifier (`"com.apple.foundationmodels.system.default"`, `"com.google.android.aicore.gemini-nano"`).
        system_model_id: String,
        /// Context window reported by the OS runtime.
        context_window_tokens: u32,
    },
    /// OS system model weights are currently being downloaded by the OS in the background.
    Downloading {
        /// Human-readable progress or status message from the OS.
        detail: String,
    },
    /// OS system model is unavailable on this host (e.g. Apple Intelligence disabled in Settings,
    /// non-eligible hardware, or running on Linux/Windows desktop without an OS NPU daemon).
    Unavailable {
        /// Machine-readable reason code (`"apple_intelligence_not_enabled"`, `"aicore_not_installed"`, `"unsupported_host_os"`).
        reason: String,
        /// Human-readable diagnostic message.
        detail: String,
    },
}

impl OsSystemRuntimeStatus {
    /// Returns `true` if the OS NPU/ANE runtime is ready to serve inference immediately.
    #[must_use]
    pub const fn is_ready(&self) -> bool {
        matches!(self, Self::Ready { .. })
    }

    /// Maps this OS runtime status onto the catalogue [`ModelStatus`] enum.
    #[must_use]
    pub const fn to_catalogue_status(&self) -> ModelStatus {
        match self {
            Self::Ready { .. } => ModelStatus::Ready,
            Self::Downloading { .. } => ModelStatus::Downloading,
            Self::Unavailable { .. } => ModelStatus::Failed,
        }
    }

    /// Human-readable status message for UI cards and CLI tables.
    #[must_use]
    pub fn status_message(&self) -> String {
        match self {
            Self::Ready {
                system_model_id,
                context_window_tokens,
            } => format!(
                "Ready on OS NPU/ANE ({system_model_id}, {context_window_tokens} ctx, 0 MB app RAM)"
            ),
            Self::Downloading { detail } => format!("OS downloading model assets: {detail}"),
            Self::Unavailable { reason, detail } => {
                format!("OS runtime unavailable ({reason}): {detail}")
            }
        }
    }
}

/// Unified algebraic descriptor for any model in `ferrisLM`, bringing together:
/// 1. [`Self::OsSystem`]: Out-of-process OS NPU/ANE models (`Apple Intelligence`, `Android Gemini Nano`, `window.ai`),
/// 2. [`Self::LocalWeights`]: Self-hosted local weight checkpoints (`flm-engine` `.safetensors`/`.gguf`),
/// 3. [`Self::CloudApi`]: Remote HTTP/SSE cloud endpoints (`Google`, `Anthropic`, `OpenAI`, `Mistral`, `OpenRouter`, `FlmServe`).
#[derive(Debug, Clone, PartialEq)]
pub enum ModelRuntimeDescriptor {
    /// Built-in OS NPU/ANE system model (`0 B` app RAM overhead, `0 B` app disk footprint).
    OsSystem {
        /// Catalogue configuration for this OS model.
        config: OsSystemModelEntryConfig,
        /// Live availability probed from the host OS bridge.
        availability: OsSystemRuntimeStatus,
    },
    /// Self-hosted local weight checkpoint (`flm-engine` GPU/CPU).
    LocalWeights {
        /// Canonical Hugging Face repository (`"owner/name"`), if mapped to a known alias.
        hub_repo: Option<String>,
        /// On-disk checkpoint entry when installed locally.
        installed: Option<ModelEntry>,
        /// Installed or estimated weight footprint in bytes.
        weight_bytes: u64,
    },
    /// Remote HTTP/SSE cloud API endpoint (`[[model_tiers.remote_models]]`).
    CloudApi {
        /// Cloud endpoint configuration and inferred capabilities.
        endpoint: RemoteModelEntryConfig,
    },
}

impl ModelRuntimeDescriptor {
    /// Returns the canonical 3-way [`ModelRuntimeFamily`] (`OsSystem`, `LocalWeights`, or `CloudApi`).
    #[must_use]
    pub const fn family(&self) -> ModelRuntimeFamily {
        match self {
            Self::OsSystem { .. } => ModelRuntimeFamily::OsSystem,
            Self::LocalWeights { .. } => ModelRuntimeFamily::LocalWeights,
            Self::CloudApi { .. } => ModelRuntimeFamily::CloudApi,
        }
    }

    /// Concise provider label for UI badges and CLI `flm models list` tables.
    #[must_use]
    pub fn provider_label(&self) -> String {
        match self {
            Self::OsSystem { config, .. } => config.preset.provider_label().to_owned(),
            Self::LocalWeights { installed, .. } => {
                if installed.is_some() {
                    "Local Weights (Installed)".to_owned()
                } else {
                    "Local Weights (Downloadable)".to_owned()
                }
            }
            Self::CloudApi { endpoint } => format!("Cloud API ({})", endpoint.preset.as_str()),
        }
    }

    /// Resident memory overhead in bytes inside the `ferrisLM` app process (`0 B` for `OsSystem` and `CloudApi`).
    #[must_use]
    pub const fn app_ram_overhead_bytes(&self) -> u64 {
        match self {
            Self::OsSystem { .. } | Self::CloudApi { .. } => 0,
            Self::LocalWeights { weight_bytes, .. } => *weight_bytes,
        }
    }

    /// Disk storage consumed inside the `ferrisLM` app sandbox (`0 B` for `OsSystem` and `CloudApi`).
    #[must_use]
    pub fn app_disk_bytes(&self) -> u64 {
        match self {
            Self::OsSystem { .. } | Self::CloudApi { .. } => 0,
            Self::LocalWeights { installed, .. } => {
                installed.as_ref().map_or(0, |e| e.disk_usage_bytes)
            }
        }
    }

    /// Returns `true` if this model executes strictly on the physical device (`OsSystem` or `LocalWeights`).
    #[must_use]
    pub const fn executes_on_device(&self) -> bool {
        self.family().executes_on_device()
    }
}

/// Request payload dispatched to the host OS NPU/ANE local model bridge during chat/agent turns.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OsSystemChatRequest {
    /// Unique request correlation ID (`OsPromptRequestId`) for streaming callbacks.
    #[serde(default)]
    pub request_id: OsPromptRequestId,
    /// OS system preset (`AppleFoundationModelsIos`, `AndroidAiCoreGeminiNano`, etc.).
    pub preset: OsSystemProviderPreset,
    /// Optional system instructions extracted from `Role::System` messages and active tool schemas.
    pub system_instructions: Option<String>,
    /// Formatted conversation prompt text.
    pub user_prompt: String,
    /// Maximum output tokens to generate.
    pub max_tokens: u32,
    /// Sampling temperature (`0.0`–`2.0`).
    pub temperature: f32,
    /// Optional guided JSON schema (`@Generable` on iOS / structured output hint).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub response_json_schema: Option<String>,
}

/// Correlated streaming event emitted by the native OS NPU bridge (`HostDeviceBridgePlugin.{swift,kt}`
/// or `window.ai.languageModel.promptStreaming`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "event", rename_all = "snake_case")]
pub enum OsSystemStreamEvent {
    /// Incremental or cumulative text delta for `request_id`.
    Delta {
        /// Correlated prompt request ID.
        request_id: OsPromptRequestId,
        /// Incremental token/character delta text.
        delta: String,
    },
    /// Stream completion signal for `request_id`.
    Complete {
        /// Correlated prompt request ID.
        request_id: OsPromptRequestId,
        /// Optional full completion text (if any suffix was not yet emitted via `Delta`).
        #[serde(default)]
        final_text: Option<String>,
    },
    /// Stream failure reported by the native OS runtime for `request_id`.
    Error {
        /// Correlated prompt request ID.
        request_id: OsPromptRequestId,
        /// Diagnostic error message from `FoundationModels`, `AICore`, or `window.ai`.
        message: String,
    },
}

/// Host callback trait for executing inference on an OS system NPU/ANE model (`FoundationModels` / `AICore`).
pub trait OsSystemRuntimeHandler: Send + Sync + fmt::Debug {
    /// Queries the live readiness of `preset` on the current host device.
    fn query_status(&self, preset: OsSystemProviderPreset) -> OsSystemRuntimeStatus;

    /// Executes a synchronous or bridged generation pass on the OS local model.
    ///
    /// # Errors
    /// Returns an error string if the OS runtime is unavailable, safety guardrail tripped, or generation failed.
    fn generate(&self, request: &OsSystemChatRequest) -> Result<String, String>;
}

/// Callback invoked when [`OsSystemInferenceBackend`] dispatches an [`OsSystemChatRequest`]
/// to the host FFI / `MethodChannel` / `window.ai` bridge for asynchronous streaming.
pub type OsRequestDispatchCallback =
    Arc<dyn Fn(&OsSystemChatRequest) -> Result<(), String> + Send + Sync>;

#[derive(Debug)]
struct PendingOsStreamingState {
    request: OsSystemChatRequest,
    events: VecDeque<TokenEvent>,
    accumulated_text: String,
    dispatched: bool,
    finished: bool,
    aborted: bool,
    error: Option<String>,
    notify: Arc<Notify>,
}

/// Process-wide registry tracking live [`OsSystemRuntimeStatus`] and streaming sessions.
///
/// Synchronizes queued and request-correlated completions from iOS (`HostDeviceBridgePlugin.swift`),
/// Android (`HostDeviceBridgePlugin.kt`), Web (`window.ai.languageModel`), or tests.
pub struct SharedOsSystemRuntimeRegistry {
    statuses: RwLock<BTreeMap<OsSystemProviderPreset, OsSystemRuntimeStatus>>,
    custom_handler: RwLock<Option<Arc<dyn OsSystemRuntimeHandler>>>,
    request_dispatch_handler: RwLock<Option<OsRequestDispatchCallback>>,
    host_bridge_polling_enabled: AtomicBool,
    bridged_completions: RwLock<BTreeMap<OsSystemProviderPreset, String>>,
    pending_requests: RwLock<BTreeMap<OsPromptRequestId, Arc<Mutex<PendingOsStreamingState>>>>,
    completed_by_request: RwLock<BTreeMap<OsPromptRequestId, String>>,
}

impl Default for SharedOsSystemRuntimeRegistry {
    fn default() -> Self {
        Self {
            statuses: RwLock::new(BTreeMap::new()),
            custom_handler: RwLock::new(None),
            request_dispatch_handler: RwLock::new(None),
            host_bridge_polling_enabled: AtomicBool::new(false),
            bridged_completions: RwLock::new(BTreeMap::new()),
            pending_requests: RwLock::new(BTreeMap::new()),
            completed_by_request: RwLock::new(BTreeMap::new()),
        }
    }
}

impl fmt::Debug for SharedOsSystemRuntimeRegistry {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SharedOsSystemRuntimeRegistry")
            .field("statuses", &self.statuses)
            .field("custom_handler", &self.custom_handler)
            .field(
                "has_request_dispatch_handler",
                &self
                    .request_dispatch_handler
                    .read()
                    .is_ok_and(|g| g.is_some()),
            )
            .field(
                "host_bridge_polling_enabled",
                &self.host_bridge_polling_enabled.load(Ordering::Relaxed),
            )
            .field("bridged_completions", &self.bridged_completions)
            .field("pending_requests", &self.pending_requests)
            .field("completed_by_request", &self.completed_by_request)
            .finish()
    }
}

impl SharedOsSystemRuntimeRegistry {
    /// Creates a new registry with default platform status detection.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Updates the live [`OsSystemRuntimeStatus`] for `preset` (called by FFI `sync_os_local_model_availability`).
    pub fn set_status(&self, preset: OsSystemProviderPreset, status: OsSystemRuntimeStatus) {
        self.statuses
            .write()
            .unwrap_or_else(crate::db_recovery::recover_poisoned_lock)
            .insert(preset, status);
    }

    /// Registers a custom [`OsSystemRuntimeHandler`] implementation.
    pub fn set_handler(&self, handler: Option<Arc<dyn OsSystemRuntimeHandler>>) {
        *self
            .custom_handler
            .write()
            .unwrap_or_else(crate::db_recovery::recover_poisoned_lock) = handler;
    }

    /// Registers an asynchronous request-dispatch callback hook invoked whenever an [`OsSystemChatRequest`]
    /// is initiated over FFI / `MethodChannel` / `window.ai.languageModel`.
    pub fn set_request_dispatch_handler(&self, handler: Option<OsRequestDispatchCallback>) {
        *self
            .request_dispatch_handler
            .write()
            .unwrap_or_else(crate::db_recovery::recover_poisoned_lock) = handler;
    }

    /// Marks the host OS bridge polling pump as active (`HostDeviceBridgePlugin` / FFI poll loop),
    /// allowing [`OsSystemInferenceBackend::generate_stream`] to queue requests for asynchronous
    /// claim via [`Self::claim_pending_requests`] and live streaming via [`Self::apply_stream_event`].
    pub fn enable_host_bridge_polling(&self) {
        self.host_bridge_polling_enabled
            .store(true, Ordering::Release);
    }

    /// Sets whether the host OS bridge polling pump is active (used by production FFI init and tests).
    pub fn set_host_bridge_polling_enabled(&self, enabled: bool) {
        self.host_bridge_polling_enabled
            .store(enabled, Ordering::Release);
    }

    /// Returns `true` when the host OS bridge polling pump is active.
    #[must_use]
    pub fn is_host_bridge_polling_enabled(&self) -> bool {
        self.host_bridge_polling_enabled.load(Ordering::Acquire)
    }

    pub(crate) fn has_custom_handler(&self) -> bool {
        self.custom_handler
            .read()
            .unwrap_or_else(crate::db_recovery::recover_poisoned_lock)
            .is_some()
    }

    pub(crate) fn has_bridged_response(&self, preset: OsSystemProviderPreset) -> bool {
        self.bridged_completions
            .read()
            .unwrap_or_else(crate::db_recovery::recover_poisoned_lock)
            .contains_key(&preset)
    }

    pub(crate) fn mark_request_dispatched(&self, req_id: &OsPromptRequestId) {
        if let Some(state_arc) = self.get_pending_state(req_id) {
            let mut state = state_arc
                .lock()
                .unwrap_or_else(crate::db_recovery::recover_poisoned_lock);
            state.dispatched = true;
        }
    }

    /// Registers a pending [`OsSystemChatRequest`] correlated by its [`OsPromptRequestId`].
    pub fn register_pending_request(&self, mut request: OsSystemChatRequest) -> OsPromptRequestId {
        self.register_pending_request_mut(&mut request)
    }

    fn register_pending_request_mut(&self, request: &mut OsSystemChatRequest) -> OsPromptRequestId {
        if request.request_id.as_str().trim().is_empty() {
            request.request_id = OsPromptRequestId::next_monotonic(request.preset);
        }
        let req_id = request.request_id.clone();
        let state = Arc::new(Mutex::new(PendingOsStreamingState {
            request: request.clone(),
            events: VecDeque::new(),
            accumulated_text: String::new(),
            dispatched: false,
            finished: false,
            aborted: false,
            error: None,
            notify: Arc::new(Notify::new()),
        }));
        self.pending_requests
            .write()
            .unwrap_or_else(crate::db_recovery::recover_poisoned_lock)
            .insert(req_id.clone(), state);
        req_id
    }

    /// Pushes an incremental streaming token delta for `request_id` from `LanguageModelSession.streamResponse`,
    /// Android `ML Kit GenAI`, or `window.ai.languageModel.promptStreaming`.
    pub fn push_streaming_delta(
        &self,
        request_id: &OsPromptRequestId,
        delta_text: impl Into<String>,
    ) -> bool {
        let delta = delta_text.into();
        let Some(state_arc) = self.get_pending_state(request_id) else {
            return false;
        };
        let notify = {
            let mut state = state_arc
                .lock()
                .unwrap_or_else(crate::db_recovery::recover_poisoned_lock);
            if state.finished || state.aborted {
                return false;
            }
            if !delta.is_empty() {
                state.accumulated_text.push_str(&delta);
                state.events.push_back(TokenEvent::Content(delta));
            }
            Arc::clone(&state.notify)
        };
        notify.notify_one();
        true
    }

    /// Marks the streaming request `request_id` as completed, flushing any remaining suffix in `final_text`
    /// and emitting [`TokenEvent::Finish`].
    pub fn complete_streaming_request(
        &self,
        request_id: &OsPromptRequestId,
        final_text: Option<String>,
    ) -> bool {
        let Some(state_arc) = self.get_pending_state(request_id) else {
            return false;
        };
        let (notify, completed_text) = {
            let mut state = state_arc
                .lock()
                .unwrap_or_else(crate::db_recovery::recover_poisoned_lock);
            if state.finished {
                return false;
            }
            if let Some(full) = final_text {
                let suffix = if state.accumulated_text.is_empty() {
                    full.as_str()
                } else {
                    full.strip_prefix(&state.accumulated_text).unwrap_or("")
                };
                if !suffix.is_empty() {
                    state.accumulated_text.push_str(suffix);
                    state
                        .events
                        .push_back(TokenEvent::Content(suffix.to_owned()));
                }
            }
            state.events.push_back(TokenEvent::Finish);
            state.finished = true;
            (Arc::clone(&state.notify), state.accumulated_text.clone())
        };
        self.completed_by_request
            .write()
            .unwrap_or_else(crate::db_recovery::recover_poisoned_lock)
            .insert(request_id.clone(), completed_text);
        notify.notify_one();
        true
    }

    /// Fails the streaming request `request_id` with `error_message` and wakes any awaiting stream consumer.
    pub fn fail_streaming_request(
        &self,
        request_id: &OsPromptRequestId,
        error_message: impl Into<String>,
    ) -> bool {
        let msg = error_message.into();
        let Some(state_arc) = self.get_pending_state(request_id) else {
            return false;
        };
        let notify = {
            let mut state = state_arc
                .lock()
                .unwrap_or_else(crate::db_recovery::recover_poisoned_lock);
            state.events.push_back(TokenEvent::Error(msg.clone()));
            state.error = Some(msg);
            state.finished = true;
            Arc::clone(&state.notify)
        };
        notify.notify_one();
        true
    }

    /// Applies a structured [`OsSystemStreamEvent`] (`Delta`, `Complete`, or `Error`) to the correlated request.
    pub fn apply_stream_event(&self, event: OsSystemStreamEvent) -> bool {
        match event {
            OsSystemStreamEvent::Delta { request_id, delta } => {
                self.push_streaming_delta(&request_id, delta)
            }
            OsSystemStreamEvent::Complete {
                request_id,
                final_text,
            } => self.complete_streaming_request(&request_id, final_text),
            OsSystemStreamEvent::Error {
                request_id,
                message,
            } => self.fail_streaming_request(&request_id, message),
        }
    }

    /// Parses a JSON streaming callback payload from `HostDeviceBridgePlugin.{swift,kt}` or `window.ai.languageModel`
    /// and routes it to the correlated [`OsPromptRequestId`].
    ///
    /// # Errors
    /// Returns an error string if `raw_json` is malformed or no correlated request matches `request_id`.
    pub fn ingest_bridge_stream_json(&self, raw_json: &str) -> Result<OsPromptRequestId, String> {
        let event: OsSystemStreamEvent = serde_json::from_str(raw_json)
            .map_err(|e| format!("invalid OS system stream event JSON: {e}"))?;
        let req_id = match &event {
            OsSystemStreamEvent::Delta { request_id, .. }
            | OsSystemStreamEvent::Complete { request_id, .. }
            | OsSystemStreamEvent::Error { request_id, .. } => request_id.clone(),
        };
        if !self.apply_stream_event(event) {
            return Err(format!(
                "no active OS streaming request found for request_id '{req_id}'"
            ));
        }
        Ok(req_id)
    }

    /// Returns a snapshot of all currently active (unfinished) [`OsSystemChatRequest`]s.
    #[must_use]
    pub fn pending_requests_snapshot(&self) -> Vec<OsSystemChatRequest> {
        let guard = self
            .pending_requests
            .read()
            .unwrap_or_else(crate::db_recovery::recover_poisoned_lock);
        let mut active = Vec::new();
        for state_arc in guard.values() {
            let state = state_arc
                .lock()
                .unwrap_or_else(crate::db_recovery::recover_poisoned_lock);
            if !state.finished && !state.aborted {
                active.push(state.request.clone());
            }
        }
        drop(guard);
        active
    }

    /// Atomically claims and returns all unfinished, non-aborted [`OsSystemChatRequest`]s that
    /// have not yet been dispatched to the host OS bridge, marking them `dispatched = true` so
    /// subsequent polls never double-dispatch an in-flight stream.
    #[must_use]
    pub fn claim_pending_requests(&self) -> Vec<OsSystemChatRequest> {
        let guard = self
            .pending_requests
            .read()
            .unwrap_or_else(crate::db_recovery::recover_poisoned_lock);
        let mut claimed = Vec::new();
        for state_arc in guard.values() {
            let mut state = state_arc
                .lock()
                .unwrap_or_else(crate::db_recovery::recover_poisoned_lock);
            if !state.finished && !state.aborted && !state.dispatched {
                state.dispatched = true;
                claimed.push(state.request.clone());
            }
        }
        drop(guard);
        claimed
    }

    /// Registers a one-shot bridged completion for `preset` (used by FFI completion bridge and integration tests).
    pub fn set_bridged_response(&self, preset: OsSystemProviderPreset, response_text: String) {
        self.bridged_completions
            .write()
            .unwrap_or_else(crate::db_recovery::recover_poisoned_lock)
            .insert(preset, response_text);
    }

    /// Queries the current [`OsSystemRuntimeStatus`] for `preset`.
    #[must_use]
    pub fn status_for(&self, preset: OsSystemProviderPreset) -> OsSystemRuntimeStatus {
        let handler_opt = self
            .custom_handler
            .read()
            .unwrap_or_else(crate::db_recovery::recover_poisoned_lock)
            .clone();
        if let Some(handler) = handler_opt {
            return handler.query_status(preset);
        }
        let status_opt = self
            .statuses
            .read()
            .unwrap_or_else(crate::db_recovery::recover_poisoned_lock)
            .get(&preset)
            .cloned();
        if let Some(status) = status_opt {
            return status;
        }
        default_host_os_runtime_status(preset)
    }

    fn take_completed_by_request(&self, req_id: &OsPromptRequestId) -> Option<String> {
        self.completed_by_request
            .write()
            .unwrap_or_else(crate::db_recovery::recover_poisoned_lock)
            .remove(req_id)
    }

    fn remove_pending_request(&self, req_id: &OsPromptRequestId) {
        self.pending_requests
            .write()
            .unwrap_or_else(crate::db_recovery::recover_poisoned_lock)
            .remove(req_id);
    }

    fn get_pending_state(
        &self,
        req_id: &OsPromptRequestId,
    ) -> Option<Arc<Mutex<PendingOsStreamingState>>> {
        self.pending_requests
            .read()
            .unwrap_or_else(crate::db_recovery::recover_poisoned_lock)
            .get(req_id)
            .cloned()
    }

    /// Executes generation for `request`, failing loudly if the OS runtime is unavailable.
    ///
    /// # Errors
    /// Returns an error string if the OS runtime is not `Ready` or no completion handler is wired.
    pub fn generate(&self, request: &OsSystemChatRequest) -> Result<String, String> {
        let custom_opt = self
            .custom_handler
            .read()
            .unwrap_or_else(crate::db_recovery::recover_poisoned_lock)
            .clone();
        if let Some(handler) = custom_opt {
            return handler.generate(request);
        }
        match self.status_for(request.preset) {
            OsSystemRuntimeStatus::Ready { .. } => {
                if let Some(resp) = self.take_completed_by_request(&request.request_id) {
                    return Ok(resp);
                }
                let dispatch_opt = self
                    .request_dispatch_handler
                    .read()
                    .unwrap_or_else(crate::db_recovery::recover_poisoned_lock)
                    .clone();
                if let Some(dispatch_fn) = dispatch_opt {
                    let mut dispatched_req = request.clone();
                    let req_id = self.register_pending_request_mut(&mut dispatched_req);
                    if let Err(err) = dispatch_fn(&dispatched_req) {
                        self.remove_pending_request(&req_id);
                        return Err(err);
                    }
                    if let Some(resp) = self.take_completed_by_request(&req_id) {
                        self.remove_pending_request(&req_id);
                        return Ok(resp);
                    }
                    if let Some(state_arc) = self.get_pending_state(&req_id) {
                        let outcome = {
                            let state = state_arc
                                .lock()
                                .unwrap_or_else(crate::db_recovery::recover_poisoned_lock);
                            if let Some(ref err_msg) = state.error {
                                Some(Err(err_msg.clone()))
                            } else if !state.accumulated_text.is_empty() {
                                Some(Ok(state.accumulated_text.clone()))
                            } else {
                                None
                            }
                        };
                        self.remove_pending_request(&req_id);
                        if let Some(res) = outcome {
                            return res;
                        }
                    }
                }
                let bridged_opt = self
                    .bridged_completions
                    .write()
                    .unwrap_or_else(crate::db_recovery::recover_poisoned_lock)
                    .remove(&request.preset);
                if let Some(resp) = bridged_opt {
                    return Ok(resp);
                }
                Err(format!(
                    "OS local model '{}' is Ready, but no completion was returned by the host OS bridge for request '{}'",
                    request.preset.canonical_catalogue_id(),
                    request.request_id
                ))
            }
            OsSystemRuntimeStatus::Downloading { detail } => Err(format!(
                "OS local model '{}' is still downloading in the background: {detail}",
                request.preset.canonical_catalogue_id()
            )),
            OsSystemRuntimeStatus::Unavailable { reason, detail } => Err(format!(
                "OS local model '{}' is unavailable on this device ({reason}): {detail}",
                request.preset.canonical_catalogue_id()
            )),
        }
    }
}

static GLOBAL_OS_SYSTEM_REGISTRY: OnceLock<Arc<SharedOsSystemRuntimeRegistry>> = OnceLock::new();

/// Returns the process-wide [`SharedOsSystemRuntimeRegistry`] singleton.
#[must_use]
pub fn global_os_system_runtime_registry() -> &'static Arc<SharedOsSystemRuntimeRegistry> {
    GLOBAL_OS_SYSTEM_REGISTRY.get_or_init(|| Arc::new(SharedOsSystemRuntimeRegistry::new()))
}

fn default_host_os_runtime_status(preset: OsSystemProviderPreset) -> OsSystemRuntimeStatus {
    let (reason, detail) = match preset {
        OsSystemProviderPreset::AppleFoundationModelsIos if cfg!(target_os = "ios") => (
            "awaiting_host_bridge_probe",
            "Call sync_os_local_model_availability from HostDeviceBridgePlugin.swift to activate iOS FoundationModels",
        ),
        OsSystemProviderPreset::AppleFoundationModelsIos => (
            "requires_ios_26_or_later",
            "Apple FoundationModels (iOS ANE) requires an iOS/iPadOS 26+ Apple Intelligence device",
        ),
        OsSystemProviderPreset::AppleFoundationModelsMacos if cfg!(target_os = "macos") => (
            "awaiting_host_bridge_probe",
            "Call sync_os_local_model_availability to activate macOS FoundationModels",
        ),
        OsSystemProviderPreset::AppleFoundationModelsMacos => (
            "requires_macos_26_or_later",
            "Apple FoundationModels (macOS ANE) requires a macOS 26+ Apple Silicon Mac",
        ),
        OsSystemProviderPreset::AndroidAiCoreGeminiNano if cfg!(target_os = "android") => (
            "awaiting_host_bridge_probe",
            "Call sync_os_local_model_availability from HostDeviceBridgePlugin.kt to activate Android AICore Gemini Nano",
        ),
        OsSystemProviderPreset::AndroidAiCoreGeminiNano => (
            "requires_android_aicore",
            "Gemini Nano (AICore NPU) requires an Android 14+ device with Google AICore",
        ),
        OsSystemProviderPreset::WebBuiltInPromptApi => (
            "requires_browser_window_ai",
            "Browser Built-In AI requires a browser exposing window.ai.languageModel",
        ),
    };
    OsSystemRuntimeStatus::Unavailable {
        reason: reason.to_owned(),
        detail: detail.to_owned(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn test_os_streaming_handle_surfaces_error_event_and_cleans_up_pending_requests() {
        let registry = Arc::new(SharedOsSystemRuntimeRegistry::new());
        let preset = OsSystemProviderPreset::AppleFoundationModelsIos;
        registry.set_status(
            preset,
            OsSystemRuntimeStatus::Ready {
                system_model_id: "com.apple.foundationmodels.system.default".to_owned(),
                context_window_tokens: 4096,
            },
        );

        let observed_req_id = Arc::new(Mutex::new(String::new()));
        let observed_clone = Arc::clone(&observed_req_id);
        let reg_for_cb = Arc::clone(&registry);
        registry.set_request_dispatch_handler(Some(Arc::new(move |req| {
            *observed_clone
                .lock()
                .unwrap_or_else(crate::db_recovery::recover_poisoned_lock) =
                req.request_id.as_str().to_owned();
            reg_for_cb.fail_streaming_request(&req.request_id, "guardrail tripped mid-stream");
            Ok(())
        })));

        let backend = OsSystemInferenceBackend::new(
            OsSystemModelEntryConfig::from_preset(preset),
            Arc::clone(&registry),
        );
        let chat_req = OsSystemChatRequest {
            request_id: OsPromptRequestId::new(""),
            preset,
            system_instructions: None,
            user_prompt: "Test prompt".to_owned(),
            max_tokens: 128,
            temperature: 0.2,
            response_json_schema: None,
        };

        let mut handle = backend
            .generate_stream(&chat_req)
            .expect("generate_stream must succeed when dispatch_fn returns Ok");
        let dispatched_id = observed_req_id
            .lock()
            .unwrap_or_else(crate::db_recovery::recover_poisoned_lock)
            .clone();
        assert!(
            !dispatched_id.is_empty(),
            "dispatch_fn must receive a non-empty assigned request_id"
        );

        let first_ev = handle.next_event().await;
        assert_eq!(
            first_ev,
            Some(TokenEvent::Error("guardrail tripped mid-stream".to_owned()))
        );
        assert_eq!(handle.next_event().await, None);
        assert!(
            registry
                .pending_requests
                .read()
                .unwrap_or_else(crate::db_recovery::recover_poisoned_lock)
                .is_empty(),
            "pending_requests must be cleaned up after stream error/completion"
        );
    }

    #[tokio::test]
    async fn test_host_bridge_polling_claims_once_and_streams_end_to_end() {
        let registry = Arc::new(SharedOsSystemRuntimeRegistry::new());
        let preset = OsSystemProviderPreset::AppleFoundationModelsMacos;
        registry.set_status(
            preset,
            OsSystemRuntimeStatus::Ready {
                system_model_id: "apple.foundation-models.system-default".to_owned(),
                context_window_tokens: 4096,
            },
        );
        registry.enable_host_bridge_polling();

        let backend = OsSystemInferenceBackend::new(
            OsSystemModelEntryConfig::from_preset(preset),
            Arc::clone(&registry),
        );
        let chat_req = OsSystemChatRequest {
            request_id: OsPromptRequestId::new(""),
            preset,
            system_instructions: Some("Be concise.".to_owned()),
            user_prompt: "Say hello".to_owned(),
            max_tokens: 64,
            temperature: 0.2,
            response_json_schema: None,
        };

        let mut handle = backend
            .generate_stream(&chat_req)
            .expect("host-bridge polling mode must return async streaming handle without request_dispatch_handler");
        let first_claim = registry.claim_pending_requests();
        assert_eq!(
            first_claim.len(),
            1,
            "first claim must return the queued request"
        );
        let claimed_id = first_claim
            .into_iter()
            .next()
            .expect("claimed request must exist")
            .request_id;
        assert!(
            registry.claim_pending_requests().is_empty(),
            "second claim must return empty so in-flight requests are never double-dispatched"
        );

        assert!(registry.apply_stream_event(OsSystemStreamEvent::Delta {
            request_id: claimed_id.clone(),
            delta: "Hello ".to_owned(),
        }));
        assert!(registry.apply_stream_event(OsSystemStreamEvent::Complete {
            request_id: claimed_id,
            final_text: Some("Hello world!".to_owned()),
        }));

        assert_eq!(
            handle.next_event().await,
            Some(TokenEvent::Content("Hello ".to_owned()))
        );
        assert_eq!(
            handle.next_event().await,
            Some(TokenEvent::Content("world!".to_owned()))
        );
        assert_eq!(handle.next_event().await, Some(TokenEvent::Finish));
        assert_eq!(handle.next_event().await, None);
        assert!(
            registry
                .pending_requests
                .read()
                .unwrap_or_else(crate::db_recovery::recover_poisoned_lock)
                .is_empty(),
            "pending_requests must be empty after stream finishes"
        );
    }
}
