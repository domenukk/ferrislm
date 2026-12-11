//! Telemetry tracker, broadcast status events, and bounded [`LiveRemoteGenerationHandle`]
//! for [`super::live_stream`].

use std::{
    collections::VecDeque,
    sync::{
        Arc, Mutex, RwLock,
        atomic::{AtomicBool, Ordering},
    },
};

use flm_agent::backend::{GenerationHandle, NextEventFuture, TokenEvent};

#[cfg(not(target_arch = "wasm32"))]
use crate::remote_transport::HttpClientTransport;
use crate::remote_transport::{RemoteConnectionState, RemoteQuotaSnapshot};

/// Maximum total byte footprint (`32 MiB`) buffered in `wasm32`'s lossless `VecDeque<TokenEvent>`.
pub(crate) const MAX_BUFFERED_WASM_STREAM_BYTES: usize = 32 * 1024 * 1024;

#[derive(Default)]
pub(crate) struct BoundedStreamEventBuffer {
    events: VecDeque<TokenEvent>,
    total_bytes: usize,
    overflowed: bool,
}

impl BoundedStreamEventBuffer {
    pub(crate) fn push_bounded(&mut self, event: TokenEvent) {
        if self.overflowed {
            return;
        }
        let approx_bytes = match &event {
            TokenEvent::Content(s) | TokenEvent::Reasoning(s) | TokenEvent::Error(s) => {
                s.len().saturating_add(16)
            }
            _ => 16,
        };
        if !matches!(event, TokenEvent::Finish | TokenEvent::Error(_))
            && self.total_bytes.saturating_add(approx_bytes) > MAX_BUFFERED_WASM_STREAM_BYTES
        {
            self.overflowed = true;
            self.events.push_back(TokenEvent::Error(format!(
                "buffered SSE stream exceeded {MAX_BUFFERED_WASM_STREAM_BYTES} byte limit"
            )));
            return;
        }
        self.total_bytes = self.total_bytes.saturating_add(approx_bytes);
        self.events.push_back(event);
    }

    pub(crate) fn take_events(&mut self) -> VecDeque<TokenEvent> {
        self.total_bytes = 0;
        std::mem::take(&mut self.events)
    }
}

pub(crate) enum EventDeliverySink {
    Channel(tokio::sync::mpsc::Sender<TokenEvent>),
    Buffered(Arc<Mutex<BoundedStreamEventBuffer>>),
}

/// Callback invoked whenever [`super::RemoteHttpBackend`] transitions to a new [`RemoteConnectionState`].
pub type ConnectionStateCallback = Arc<dyn Fn(RemoteConnectionState) + Send + Sync + 'static>;

/// Broadcast notification published whenever a remote HTTP transport transitions its connection state (`§12.5`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RemoteTransportStatusEvent {
    /// Current connection state (`Connected`, `Reconnecting`, `RateLimited`, `DegradedMobileLink`, `FellBackToLocal`, `Offline`).
    pub state: RemoteConnectionState,
    /// Target endpoint URL.
    pub endpoint_url: String,
    /// Target model identifier.
    pub model_id: String,
    /// Optional human-readable diagnostic reason for the retry, rate-limit, or fallback.
    pub reason: Option<String>,
    /// Optional tool name currently being buffered across streaming SSE `delta.tool_calls` / `tool_use` frames.
    pub buffering_tool_name: Option<String>,
}

static GLOBAL_REMOTE_TRANSPORT_TX: std::sync::OnceLock<
    tokio::sync::broadcast::Sender<RemoteTransportStatusEvent>,
> = std::sync::OnceLock::new();

fn remote_transport_tx() -> &'static tokio::sync::broadcast::Sender<RemoteTransportStatusEvent> {
    GLOBAL_REMOTE_TRANSPORT_TX.get_or_init(|| {
        let (tx, _rx) = tokio::sync::broadcast::channel(128);
        tx
    })
}

/// Subscribes to live remote transport connection state transitions (backoff retries, rate limits, failover).
#[must_use]
pub fn subscribe_remote_transport_status()
-> tokio::sync::broadcast::Receiver<RemoteTransportStatusEvent> {
    remote_transport_tx().subscribe()
}

/// Publishes a [`RemoteTransportStatusEvent`] to all active turn stream subscribers.
pub fn publish_remote_transport_status(event: RemoteTransportStatusEvent) {
    if remote_transport_tx().send(event).is_err() {
        tracing::trace!("no active subscribers for RemoteTransportStatusEvent");
    }
}

/// Shared state tracker for [`RemoteConnectionState`] and [`RemoteQuotaSnapshot`] on a [`super::RemoteHttpBackend`].
#[derive(Clone, Default)]
pub(crate) struct RemoteBackendTelemetry {
    endpoint_url: String,
    model_id: String,
    current_state: Arc<RwLock<RemoteConnectionState>>,
    state_history: Arc<Mutex<Vec<RemoteConnectionState>>>,
    latest_quota: Arc<RwLock<Option<RemoteQuotaSnapshot>>>,
    listener: Arc<RwLock<Option<ConnectionStateCallback>>>,
}

impl std::fmt::Debug for RemoteBackendTelemetry {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RemoteBackendTelemetry")
            .field("endpoint_url", &self.endpoint_url)
            .field("model_id", &self.model_id)
            .field("current_state", &self.connection_state())
            .field("latest_quota", &self.latest_quota_snapshot())
            .finish_non_exhaustive()
    }
}

impl RemoteBackendTelemetry {
    pub(crate) fn with_target(
        endpoint_url: impl Into<String>,
        model_id: impl Into<String>,
    ) -> Self {
        Self {
            endpoint_url: endpoint_url.into(),
            model_id: model_id.into(),
            current_state: Arc::new(RwLock::new(RemoteConnectionState::Connected)),
            state_history: Arc::new(Mutex::new(vec![RemoteConnectionState::Connected])),
            latest_quota: Arc::new(RwLock::new(None)),
            listener: Arc::new(RwLock::new(None)),
        }
    }

    pub(crate) fn set_listener(&self, cb: ConnectionStateCallback) {
        let mut guard = self
            .listener
            .write()
            .unwrap_or_else(crate::db_recovery::recover_poisoned_lock);
        *guard = Some(cb);
    }

    pub(crate) fn transition(&self, next: RemoteConnectionState) {
        self.transition_with_reason(next, None);
    }

    pub(crate) fn transition_with_reason(
        &self,
        next: RemoteConnectionState,
        reason: Option<String>,
    ) {
        {
            let mut guard = self
                .current_state
                .write()
                .unwrap_or_else(crate::db_recovery::recover_poisoned_lock);
            if *guard == next && reason.is_none() {
                return;
            }
            *guard = next.clone();
        }
        {
            let mut hist = self
                .state_history
                .lock()
                .unwrap_or_else(crate::db_recovery::recover_poisoned_lock);
            if hist.last() != Some(&next) {
                hist.push(next.clone());
            }
        }
        publish_remote_transport_status(RemoteTransportStatusEvent {
            state: next.clone(),
            endpoint_url: self.endpoint_url.clone(),
            model_id: self.model_id.clone(),
            reason,
            buffering_tool_name: None,
        });
        let cb_opt = self
            .listener
            .read()
            .unwrap_or_else(crate::db_recovery::recover_poisoned_lock)
            .clone();
        if let Some(cb) = cb_opt {
            cb(next);
        }
    }

    pub(crate) fn announce_buffering_tool(&self, tool_name: &str) {
        publish_remote_transport_status(RemoteTransportStatusEvent {
            state: RemoteConnectionState::Connected,
            endpoint_url: self.endpoint_url.clone(),
            model_id: self.model_id.clone(),
            reason: None,
            buffering_tool_name: Some(tool_name.to_owned()),
        });
    }

    pub(crate) fn record_quota_snapshot(&self, snapshot: RemoteQuotaSnapshot) {
        if snapshot.is_populated() {
            let mut guard = self
                .latest_quota
                .write()
                .unwrap_or_else(crate::db_recovery::recover_poisoned_lock);
            *guard = Some(snapshot);
        }
    }

    pub(crate) fn connection_state(&self) -> RemoteConnectionState {
        self.current_state
            .read()
            .unwrap_or_else(crate::db_recovery::recover_poisoned_lock)
            .clone()
    }

    pub(crate) fn connection_state_history(&self) -> Vec<RemoteConnectionState> {
        self.state_history
            .lock()
            .unwrap_or_else(crate::db_recovery::recover_poisoned_lock)
            .clone()
    }

    pub(crate) fn latest_quota_snapshot(&self) -> Option<RemoteQuotaSnapshot> {
        self.latest_quota
            .read()
            .unwrap_or_else(crate::db_recovery::recover_poisoned_lock)
            .clone()
    }
}

/// Parameters for constructing a [`LiveRemoteGenerationHandle`].
pub(crate) struct LiveHandleInit {
    pub(crate) prefilled: VecDeque<TokenEvent>,
    pub(crate) rx: tokio::sync::mpsc::Receiver<TokenEvent>,
    pub(crate) aborted: Arc<AtomicBool>,
    pub(crate) abort_notify: Arc<tokio::sync::Notify>,
    pub(crate) stream_finished: Arc<AtomicBool>,
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) transport: Arc<dyn HttpClientTransport>,
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) is_flm_serve: bool,
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) completions_url: String,
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) api_key: Option<String>,
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) shared_completion_id: Arc<Mutex<Option<String>>>,
}

/// Live bounded [`GenerationHandle`] for SSE remote streams (`L104.B.1`, `[P1-8]`).
///
/// Uses a `512`-slot MPSC channel on native targets and a lossless byte-bounded `VecDeque` on `wasm32`.
#[derive(Debug)]
pub struct LiveRemoteGenerationHandle {
    prefilled: VecDeque<TokenEvent>,
    rx: tokio::sync::mpsc::Receiver<TokenEvent>,
    aborted: Arc<AtomicBool>,
    abort_notify: Arc<tokio::sync::Notify>,
    stream_finished: Arc<AtomicBool>,
    #[cfg(not(target_arch = "wasm32"))]
    transport: Arc<dyn HttpClientTransport>,
    #[cfg(not(target_arch = "wasm32"))]
    is_flm_serve: bool,
    #[cfg(not(target_arch = "wasm32"))]
    completions_url: String,
    #[cfg(not(target_arch = "wasm32"))]
    api_key: Option<String>,
    #[cfg(not(target_arch = "wasm32"))]
    shared_completion_id: Arc<Mutex<Option<String>>>,
    #[cfg(not(target_arch = "wasm32"))]
    delete_sent: AtomicBool,
}

impl LiveRemoteGenerationHandle {
    #[must_use]
    pub(crate) fn new(init: LiveHandleInit) -> Self {
        Self {
            prefilled: init.prefilled,
            rx: init.rx,
            aborted: init.aborted,
            abort_notify: init.abort_notify,
            stream_finished: init.stream_finished,
            #[cfg(not(target_arch = "wasm32"))]
            transport: init.transport,
            #[cfg(not(target_arch = "wasm32"))]
            is_flm_serve: init.is_flm_serve,
            #[cfg(not(target_arch = "wasm32"))]
            completions_url: init.completions_url,
            #[cfg(not(target_arch = "wasm32"))]
            api_key: init.api_key,
            #[cfg(not(target_arch = "wasm32"))]
            shared_completion_id: init.shared_completion_id,
            #[cfg(not(target_arch = "wasm32"))]
            delete_sent: AtomicBool::new(false),
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn trigger_best_effort_abort_delete(&self) {
        if self.is_flm_serve && !self.delete_sent.swap(true, Ordering::AcqRel) {
            let cid_opt = self
                .shared_completion_id
                .lock()
                .unwrap_or_else(crate::db_recovery::recover_poisoned_lock)
                .clone();
            if let Some(cid) = cid_opt {
                self.transport.abort_remote_completion(
                    self.completions_url.clone(),
                    cid,
                    self.api_key.clone(),
                );
            }
        }
    }
}

impl GenerationHandle for LiveRemoteGenerationHandle {
    fn next_event(&mut self) -> NextEventFuture<'_> {
        Box::pin(async move {
            if self.aborted.load(Ordering::Acquire) {
                return None;
            }
            if let Some(ev) = self.prefilled.pop_front() {
                if matches!(ev, TokenEvent::Finish | TokenEvent::Error(_)) {
                    self.stream_finished.store(true, Ordering::Release);
                }
                return Some(ev);
            }
            let abort_fut =
                wait_for_abort(Arc::clone(&self.aborted), Arc::clone(&self.abort_notify));
            let next_opt = tokio::select! {
                biased;
                () = abort_fut => None,
                ev = self.rx.recv() => ev,
            };
            if matches!(
                next_opt,
                None | Some(TokenEvent::Finish | TokenEvent::Error(_))
            ) {
                self.stream_finished.store(true, Ordering::Release);
            }
            next_opt
        })
    }

    fn abort(&mut self) {
        self.aborted.store(true, Ordering::Release);
        self.abort_notify.notify_waiters();
        self.prefilled.clear();
        self.rx.close();
        #[cfg(not(target_arch = "wasm32"))]
        self.trigger_best_effort_abort_delete();
    }
}

impl Drop for LiveRemoteGenerationHandle {
    fn drop(&mut self) {
        self.aborted.store(true, Ordering::Release);
        self.abort_notify.notify_waiters();
        #[cfg(not(target_arch = "wasm32"))]
        if !self.stream_finished.load(Ordering::Acquire) {
            self.trigger_best_effort_abort_delete();
        }
    }
}

pub(crate) struct AbortOnDropGuard {
    pub(crate) aborted: Arc<AtomicBool>,
    pub(crate) abort_notify: Arc<tokio::sync::Notify>,
    pub(crate) armed: bool,
}

impl AbortOnDropGuard {
    pub(crate) const fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for AbortOnDropGuard {
    fn drop(&mut self) {
        if self.armed {
            self.aborted.store(true, Ordering::Release);
            self.abort_notify.notify_waiters();
        }
    }
}

pub(crate) async fn wait_for_abort(
    aborted: Arc<AtomicBool>,
    abort_notify: Arc<tokio::sync::Notify>,
) {
    loop {
        if aborted.load(Ordering::Acquire) {
            return;
        }
        let notified = abort_notify.notified();
        if aborted.load(Ordering::Acquire) {
            return;
        }
        notified.await;
    }
}
