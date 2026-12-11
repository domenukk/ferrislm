//! `llama-server` router-mode model lifecycle (`/models/load`, `/models/unload`, `/models/sse`)
//! and resumable stream lookup/control (`/v1/streams/lookup`, `/v1/chat/completions/control`).
//!
//! Enforces `docs/design/llama_cpp_parity.md` §6.1, §6.3 (`L137.F.2`).

#![forbid(unsafe_code)]

use std::{
    collections::VecDeque,
    convert::Infallible,
    sync::{
        Arc, Mutex,
        atomic::{AtomicU64, Ordering},
    },
    time::{Duration, SystemTime, UNIX_EPOCH},
};

use axum::{
    Json,
    extract::{Query, State},
    response::{
        IntoResponse, Response,
        sse::{Event, KeepAlive, Sse},
    },
};
use futures::stream;
use serde::{Deserialize, Serialize};
use tokio::sync::broadcast;

use crate::{
    api::ollama::{
        iso8601::format_iso8601,
        tags::{is_ollama_model_loaded, set_ollama_model_loaded},
    },
    backend::ModelDigest,
    error::ApiError,
    state::AppState,
};

/// Maximum number of lifecycle SSE events buffered per server state (`L137.F.2`).
const MAX_LIFECYCLE_EVENT_HISTORY: usize = 128;

/// Default `keep_alive` window in seconds for router-loaded models (`5 minutes`).
const DEFAULT_ROUTER_KEEP_ALIVE_SECS: u64 = 300;

/// Default resident VRAM footprint in bytes reported when a model descriptor does not specify one.
const DEFAULT_RESIDENT_VRAM_BYTES: u64 = 1_420_000_000;

/// Default on-disk checkpoint size in bytes reported when a model descriptor does not specify one.
const DEFAULT_DISK_SIZE_BYTES: u64 = 4_700_000_000;

fn now_epoch_ms() -> u64 {
    match SystemTime::now().duration_since(UNIX_EPOCH) {
        Ok(d) => d
            .as_secs()
            .saturating_mul(1000)
            .saturating_add(u64::from(d.subsec_millis())),
        Err(err) => {
            tracing::warn!(error = %err, "system clock before UNIX_EPOCH in router_lifecycle");
            0
        }
    }
}

/// Lifecycle transition kind emitted over `GET /models/sse` (`L137.F.2`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ModelLifecycleEventKind {
    /// Model was loaded into active residency (`POST /models/load`).
    Loaded,
    /// Model was explicitly unloaded (`POST /models/unload`).
    Unloaded,
    /// Model was evicted due to capacity pressure or explicit eviction (`POST /models/load` / `POST /models/unload`).
    Evicted,
    /// Initial state snapshot frame on `GET /models/sse` attachment.
    Snapshot,
}

impl ModelLifecycleEventKind {
    /// Wire event string (`"loaded"`, `"unloaded"`, `"evicted"`, `"snapshot"`).
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Loaded => "loaded",
            Self::Unloaded => "unloaded",
            Self::Evicted => "evicted",
            Self::Snapshot => "snapshot",
        }
    }
}

/// Structured Server-Sent Event payload emitted by `GET /models/sse` (`L137.F.2`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelLifecycleSseEvent {
    /// Monotonically increasing sequence number (`1, 2, ...`).
    pub seq: u64,
    /// Lifecycle event type (`"loaded"`, `"unloaded"`, `"evicted"`, `"snapshot"`).
    pub event: String,
    /// Current model lifecycle status (`"loaded"`, `"unloaded"`, `"evicted"`, `"snapshot"`).
    pub status: String,
    /// Model identifier.
    pub model: String,
    /// Unix epoch timestamp in milliseconds.
    pub timestamp_ms: u64,
    /// Resident VRAM footprint in bytes (`0` when unloaded/evicted).
    pub size_vram: u64,
    /// Configured context window length in tokens.
    pub context_length: usize,
    /// Optional ISO-8601 expiration timestamp when loaded.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expires_at: Option<String>,
    /// Optional model name that triggered eviction when `status == "evicted"`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub evicted_by: Option<String>,
}

/// Active model entry tracked in the router-mode residency table (`L137.F.2`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LoadedRouterModelEntry {
    /// Model identifier.
    pub model: String,
    /// Current residency status (`"loaded"`).
    pub status: String,
    /// Unix epoch timestamp in milliseconds when loaded.
    pub loaded_at_ms: u64,
    /// Configured `keep_alive` duration in seconds.
    pub keep_alive_secs: u64,
    /// ISO-8601 expiration timestamp (`now + keep_alive_secs`).
    pub expires_at: String,
    /// On-disk checkpoint size in bytes.
    pub size: u64,
    /// Resident VRAM allocation in bytes.
    pub size_vram: u64,
    /// Active context length in tokens.
    pub context_length: usize,
    /// Content digest string (`sha256:...`).
    pub digest: String,
    /// Optional tier assignment (`"fast"`, `"thinking"`, `"coding"`, `"primary"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tier: Option<String>,
}

/// Request payload for `POST /models/load` (`docs/design/llama_cpp_parity.md` §6.1, §6.3, `L137.F.2`).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct RouterModelLoadRequest {
    /// Target model identifier to load.
    #[serde(default, alias = "name", alias = "id")]
    pub model: String,
    /// Optional tier assignment (`"fast"`, `"thinking"`, `"coding"`, `"primary"`).
    #[serde(default)]
    pub tier: Option<String>,
    /// Optional context window override in tokens (`context_length` or `n_ctx`).
    #[serde(default, alias = "n_ctx")]
    pub context_length: Option<usize>,
    /// Optional resident VRAM budget in bytes.
    #[serde(default)]
    pub size_vram: Option<u64>,
    /// Optional on-disk model size in bytes.
    #[serde(default)]
    pub size: Option<u64>,
    /// Optional keep-alive duration in seconds.
    #[serde(default)]
    pub keep_alive_secs: Option<u64>,
    /// Optional cap on simultaneously loaded models; loading beyond this cap evicts the oldest model.
    #[serde(default)]
    pub max_loaded_models: Option<usize>,
}

/// Response payload for `POST /models/load` (`L137.F.2`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RouterModelLoadResponse {
    /// Lifecycle status (`"loaded"`).
    pub status: String,
    /// Always `true` when load succeeded.
    pub success: bool,
    /// Loaded model identifier.
    pub model: String,
    /// Active context window length in tokens.
    pub context_length: usize,
    /// Resident VRAM allocation in bytes.
    pub size_vram: u64,
    /// ISO-8601 expiration timestamp.
    pub expires_at: String,
    /// Models evicted to make room for this load, if any.
    #[serde(default)]
    pub evicted_models: Vec<String>,
}

/// Request payload for `POST /models/unload` (`docs/design/llama_cpp_parity.md` §6.1, §6.3, `L137.F.2`).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct RouterModelUnloadRequest {
    /// Target model identifier to unload (defaults to the active model if omitted).
    #[serde(default, alias = "name", alias = "id")]
    pub model: Option<String>,
    /// When `true`, marks the unload transition as `"evicted"`.
    #[serde(default)]
    pub evict: Option<bool>,
    /// Optional transition reason (`"unloaded"` or `"evicted"`).
    #[serde(default)]
    pub reason: Option<String>,
}

/// Response payload for `POST /models/unload` (`L137.F.2`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RouterModelUnloadResponse {
    /// Lifecycle status (`"unloaded"` or `"evicted"`).
    pub status: String,
    /// Always `true` when unload succeeded.
    pub success: bool,
    /// Unloaded model identifier.
    pub model: String,
    /// Whether the model is now unloaded.
    pub unloaded: bool,
}

/// Query parameters for `GET /models/sse` (`L137.F.2`).
#[derive(Debug, Clone, Default, Deserialize)]
pub struct ModelsSseQuery {
    /// Optional cap on the number of SSE frames emitted before closing the stream.
    #[serde(default)]
    pub max_events: Option<usize>,
    /// When `true`, keeps the SSE stream open waiting for live broadcast events after replaying buffered history.
    #[serde(default)]
    pub follow: Option<bool>,
    /// When `"false"` or `"0"`, returns a JSON array of lifecycle events instead of SSE.
    #[serde(default)]
    pub stream: Option<String>,
}

/// Per-server-instance model residency and `/models/sse` lifecycle broadcast hub (`L174.D.1`).
#[derive(Debug)]
pub struct StateRouterLifecycleHub {
    seq: AtomicU64,
    max_loaded_models: usize,
    loaded_models: VecDeque<LoadedRouterModelEntry>,
    history: VecDeque<ModelLifecycleSseEvent>,
    tx: broadcast::Sender<ModelLifecycleSseEvent>,
}

impl Default for StateRouterLifecycleHub {
    fn default() -> Self {
        let (tx, _) = broadcast::channel(128);
        Self {
            seq: AtomicU64::new(0),
            max_loaded_models: 8,
            loaded_models: VecDeque::new(),
            history: VecDeque::new(),
            tx,
        }
    }
}

impl StateRouterLifecycleHub {
    fn push_event(
        &mut self,
        kind: ModelLifecycleEventKind,
        model: String,
        size_vram: u64,
        context_length: usize,
        expires_at: Option<String>,
        evicted_by: Option<String>,
    ) -> ModelLifecycleSseEvent {
        let seq = self.seq.fetch_add(1, Ordering::SeqCst) + 1;
        let kind_str = kind.as_str().to_owned();
        let ev = ModelLifecycleSseEvent {
            seq,
            event: kind_str.clone(),
            status: kind_str,
            model,
            timestamp_ms: now_epoch_ms(),
            size_vram,
            context_length,
            expires_at,
            evicted_by,
        };
        self.history.push_back(ev.clone());
        while self.history.len() > MAX_LIFECYCLE_EVENT_HISTORY {
            self.history.pop_front();
        }
        if let Err(err) = self.tx.send(ev.clone()) {
            tracing::trace!("No active live SSE subscribers on /models/sse: {err}");
        }
        ev
    }
}

fn hub_for_state(state: &Arc<AppState>) -> Arc<Mutex<StateRouterLifecycleHub>> {
    Arc::clone(&state.router_lifecycle_hub)
}

/// Configure the maximum number of simultaneously loaded models before LRU eviction for `state` (`L137.F.2`).
pub fn set_router_max_loaded_models_for_state(state: &Arc<AppState>, max_loaded: usize) {
    let hub = hub_for_state(state);
    let mut guard = match hub.lock() {
        Ok(g) => g,
        Err(poisoned) => {
            tracing::warn!("StateRouterLifecycleHub mutex poisoned; recovering");
            poisoned.into_inner()
        }
    };
    guard.max_loaded_models = max_loaded.max(1);
}

/// Return a snapshot of all models currently loaded via the router-mode lifecycle table for `state` (`L137.F.2`).
#[must_use]
pub fn loaded_router_models_for_state(state: &Arc<AppState>) -> Vec<LoadedRouterModelEntry> {
    let hub = hub_for_state(state);
    let guard = match hub.lock() {
        Ok(g) => g,
        Err(poisoned) => {
            tracing::warn!("StateRouterLifecycleHub mutex poisoned; recovering");
            poisoned.into_inner()
        }
    };
    guard.loaded_models.iter().cloned().collect()
}

/// Evict a specific loaded model from the router residency table and broadcast an `"evicted"` SSE event (`L137.F.2`).
pub fn evict_router_model_for_state(
    state: &Arc<AppState>,
    model: &str,
    evicted_by: Option<&str>,
) -> bool {
    let trimmed = model.trim();
    if trimmed.is_empty() {
        return false;
    }
    let hub = hub_for_state(state);
    let mut guard = match hub.lock() {
        Ok(g) => g,
        Err(poisoned) => {
            tracing::warn!("StateRouterLifecycleHub mutex poisoned; recovering");
            poisoned.into_inner()
        }
    };
    let mut removed_ctx = state.config.max_tokens_cap;
    let mut found = false;
    guard.loaded_models.retain(|entry| {
        if entry.model == trimmed
            || entry.model.strip_suffix(":latest") == Some(trimmed)
            || trimmed.strip_suffix(":latest") == Some(entry.model.as_str())
        {
            removed_ctx = entry.context_length;
            found = true;
            false
        } else {
            true
        }
    });
    guard.push_event(
        ModelLifecycleEventKind::Evicted,
        trimmed.to_owned(),
        0,
        removed_ctx,
        None,
        evicted_by.map(str::to_owned),
    );
    found
}

/// Handle `POST /models/load` (`docs/design/llama_cpp_parity.md` §6.1, §6.3, `L137.F.2`).
///
/// # Errors
/// Returns [`ApiError::BadRequest`] when `model` is empty.
pub async fn handle_models_load(
    State(state): State<Arc<AppState>>,
    Json(req): Json<RouterModelLoadRequest>,
) -> Result<Json<RouterModelLoadResponse>, ApiError> {
    let model = req.model.trim().to_owned();
    if model.is_empty() {
        return Err(ApiError::bad_request(
            "Field 'model' must not be empty for POST /models/load",
        ));
    }

    let descriptor = state.backend.model_descriptor();
    let context_length = req.context_length.filter(|&c| c > 0).unwrap_or_else(|| {
        (match state.backend.max_context_length().as_ref() {
            Some(&val) => val,
            None => 0,
        })
        .max(state.config.max_tokens_cap)
    });
    let size = req
        .size
        .or(descriptor.size_bytes)
        .unwrap_or(DEFAULT_DISK_SIZE_BYTES);
    let size_vram = req.size_vram.unwrap_or(DEFAULT_RESIDENT_VRAM_BYTES);
    let keep_alive_secs = req
        .keep_alive_secs
        .unwrap_or(DEFAULT_ROUTER_KEEP_ALIVE_SECS);
    let expires_time = SystemTime::now()
        .checked_add(Duration::from_secs(keep_alive_secs))
        .unwrap_or_else(SystemTime::now);
    let expires_at = format_iso8601(expires_time);
    let digest = descriptor.digest.as_ref().map_or_else(
        || format!("sha256:{:016x}", model.len()),
        ModelDigest::to_wire_string,
    );

    if let Some(ref tier_name) = req.tier
        && let crate::state::TrajectoryStoreAttachment::Attached(ref app) = state.trajectory_store
    {
        let slot = match tier_name.trim().to_ascii_lowercase().as_str() {
            "fast" | "tiny" | "small_local" => flm_common::tiers::ModelTierSlot::Tiny,
            _ => flm_common::tiers::ModelTierSlot::Large,
        };
        if let Err(err) = app
            .assign_active_tier_model(slot, Some(model.clone()))
            .await
        {
            tracing::debug!(error = %err, "Failed to assign active tier model during /models/load");
        }
    }

    let hub = hub_for_state(&state);
    let mut evicted_models = Vec::new();
    {
        let mut guard = match hub.lock() {
            Ok(g) => g,
            Err(poisoned) => {
                tracing::warn!("StateRouterLifecycleHub mutex poisoned; recovering");
                poisoned.into_inner()
            }
        };
        if let Some(max_cap) = req.max_loaded_models {
            guard.max_loaded_models = max_cap.max(1);
        }
        guard.loaded_models.retain(|e| e.model != model);
        while guard.loaded_models.len() >= guard.max_loaded_models {
            if let Some(oldest) = guard.loaded_models.pop_front() {
                evicted_models.push(oldest.model.clone());
                guard.push_event(
                    ModelLifecycleEventKind::Evicted,
                    oldest.model,
                    0,
                    oldest.context_length,
                    None,
                    Some(model.clone()),
                );
            } else {
                break;
            }
        }
        let entry = LoadedRouterModelEntry {
            model: model.clone(),
            status: "loaded".to_owned(),
            loaded_at_ms: now_epoch_ms(),
            keep_alive_secs,
            expires_at: expires_at.clone(),
            size,
            size_vram,
            context_length,
            digest,
            tier: req.tier.clone(),
        };
        guard.loaded_models.push_back(entry);
        guard.push_event(
            ModelLifecycleEventKind::Loaded,
            model.clone(),
            size_vram,
            context_length,
            Some(expires_at.clone()),
            None,
        );
    }

    set_ollama_model_loaded(true);
    crate::api::ollama::set_ollama_keep_alive_secs_for_state(&state, keep_alive_secs);

    Ok(Json(RouterModelLoadResponse {
        status: "loaded".to_owned(),
        success: true,
        model,
        context_length,
        size_vram,
        expires_at,
        evicted_models,
    }))
    .inspect(|_resp| {
        crate::api::flm::mark_recommendations_cache_stale_for_state(&state);
    })
}

/// Handle `POST /models/unload` (`docs/design/llama_cpp_parity.md` §6.1, §6.3, `L137.F.2`).
///
/// # Errors
/// Returns [`ApiError::BadRequest`] if an explicitly provided `model` string is whitespace-only.
pub async fn handle_models_unload(
    State(state): State<Arc<AppState>>,
    Json(req): Json<RouterModelUnloadRequest>,
) -> Result<Json<RouterModelUnloadResponse>, ApiError> {
    let default_model = state.backend.model_name().to_owned();
    let model = match req.model {
        Some(ref raw) => {
            let trimmed = raw.trim();
            if trimmed.is_empty() {
                return Err(ApiError::bad_request(
                    "Field 'model' must not be empty when provided to POST /models/unload",
                ));
            }
            trimmed.to_owned()
        }
        None => default_model.clone(),
    };

    let is_evict = req.evict.is_some_and(|b| b)
        || req
            .reason
            .as_deref()
            .is_some_and(|r| matches!(r.trim().to_ascii_lowercase().as_str(), "evict" | "evicted"));
    let event_kind = if is_evict {
        ModelLifecycleEventKind::Evicted
    } else {
        ModelLifecycleEventKind::Unloaded
    };

    let hub = hub_for_state(&state);
    let remaining_empty = {
        let mut guard = match hub.lock() {
            Ok(g) => g,
            Err(poisoned) => {
                tracing::warn!("StateRouterLifecycleHub mutex poisoned; recovering");
                poisoned.into_inner()
            }
        };
        let mut removed_ctx = state.config.max_tokens_cap;
        guard.loaded_models.retain(|entry| {
            if entry.model == model
                || entry.model.strip_suffix(":latest") == Some(model.as_str())
                || model.strip_suffix(":latest") == Some(entry.model.as_str())
            {
                removed_ctx = entry.context_length;
                false
            } else {
                true
            }
        });
        guard.push_event(event_kind, model.clone(), 0, removed_ctx, None, None);
        guard.loaded_models.is_empty()
    };

    if remaining_empty
        || model == default_model
        || model.strip_suffix(":latest") == Some(default_model.as_str())
    {
        set_ollama_model_loaded(false);
    }
    crate::api::flm::mark_recommendations_cache_stale_for_state(&state);

    Ok(Json(RouterModelUnloadResponse {
        status: event_kind.as_str().to_owned(),
        success: true,
        model,
        unloaded: true,
    }))
}

/// Handle `GET /models/sse` emitting model load/unload/evict lifecycle SSE events (`L137.F.2`).
pub async fn handle_models_sse(
    State(state): State<Arc<AppState>>,
    Query(query): Query<ModelsSseQuery>,
) -> Response {
    let hub = hub_for_state(&state);
    let (pending_events, rx, has_recorded_history) = {
        let guard = match hub.lock() {
            Ok(g) => g,
            Err(poisoned) => {
                tracing::warn!("StateRouterLifecycleHub mutex poisoned; recovering");
                poisoned.into_inner()
            }
        };
        let history_vec: VecDeque<ModelLifecycleSseEvent> = guard.history.iter().cloned().collect();
        let has_hist = !history_vec.is_empty();
        let mut queue = history_vec;
        if queue.is_empty() {
            let active_loaded = is_ollama_model_loaded();
            queue.push_back(ModelLifecycleSseEvent {
                seq: 0,
                event: ModelLifecycleEventKind::Snapshot.as_str().to_owned(),
                status: if active_loaded {
                    "loaded".to_owned()
                } else {
                    "unloaded".to_owned()
                },
                model: state.backend.model_name().to_owned(),
                timestamp_ms: now_epoch_ms(),
                size_vram: if active_loaded {
                    DEFAULT_RESIDENT_VRAM_BYTES
                } else {
                    0
                },
                context_length: state.config.max_tokens_cap,
                expires_at: None,
                evicted_by: None,
            });
        }
        (queue, guard.tx.subscribe(), has_hist)
    };

    if query
        .stream
        .as_deref()
        .is_some_and(|s| matches!(s.trim(), "false" | "0"))
    {
        let list: Vec<ModelLifecycleSseEvent> = pending_events.into_iter().collect();
        return Json(list).into_response();
    }

    let max_events = query.max_events;
    let follow_live = query.follow.unwrap_or(!has_recorded_history);

    let sse_stream = stream::unfold(
        (0usize, pending_events, rx, follow_live),
        move |(emitted, mut queue, mut receiver, keep_following)| async move {
            if let Some(limit) = max_events
                && emitted >= limit
            {
                return None;
            }
            if let Some(ev) = queue.pop_front() {
                let payload = match serde_json::to_string(&ev) {
                    Ok(s) => s,
                    Err(err) => {
                        tracing::warn!(error = %err, "Failed to serialize ModelLifecycleSseEvent");
                        "{}".to_owned()
                    }
                };
                let sse_ev = Event::default()
                    .id(ev.seq.to_string())
                    .event(ev.event)
                    .data(payload);
                return Some((
                    Ok::<Event, Infallible>(sse_ev),
                    (emitted + 1, queue, receiver, keep_following),
                ));
            }
            if !keep_following {
                return None;
            }
            match tokio::time::timeout(Duration::from_secs(5), receiver.recv()).await {
                Ok(Ok(ev)) => {
                    let payload = match serde_json::to_string(&ev) {
                        Ok(s) => s,
                        Err(err) => {
                            tracing::warn!(error = %err, "Failed to serialize live ModelLifecycleSseEvent");
                            "{}".to_owned()
                        }
                    };
                    let sse_ev = Event::default()
                        .id(ev.seq.to_string())
                        .event(ev.event)
                        .data(payload);
                    Some((
                        Ok::<Event, Infallible>(sse_ev),
                        (emitted + 1, queue, receiver, keep_following),
                    ))
                }
                Ok(Err(broadcast::error::RecvError::Lagged(skipped))) => {
                    tracing::debug!("Models SSE subscriber lagged by {skipped} events");
                    None
                }
                Ok(Err(broadcast::error::RecvError::Closed)) => None,
                Err(timeout_err) => {
                    tracing::trace!(error = %timeout_err, "Models SSE follow window elapsed");
                    None
                }
            }
        },
    );

    Sse::new(sse_stream)
        .keep_alive(KeepAlive::default())
        .into_response()
}

pub use super::router_stream_control::{
    StreamControlAction, StreamControlRequest, StreamControlResponse, StreamLookupEntry,
    StreamLookupQuery, StreamLookupResponse, apply_stream_control_action,
    apply_stream_control_action_scoped, handle_chat_completions_control, handle_streams_lookup,
    lookup_stream_entry, lookup_stream_entry_scoped, mark_active_stream_completed,
    record_active_stream_started, record_active_stream_started_scoped, record_active_stream_tokens,
    register_controllable_stream, register_stream_alias, register_stream_alias_scoped,
    wait_if_stream_paused_or_cancelled, wait_if_stream_paused_or_cancelled_bounded,
    wrap_controlled_sse_response,
};
