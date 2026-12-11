//! Persistent `.tcp_nodelay(true)` outbound binary WebSocket connection pool supporting both
//! one-way non-blocking ring forwards and multiplexed concurrent request/response chains.

use std::{
    collections::{HashMap, VecDeque},
    future::Future,
    sync::{
        Arc, Mutex, OnceLock,
        atomic::{AtomicBool, AtomicU16, Ordering},
    },
    time::Duration,
};

use futures::StreamExt as _;
use http::header::{AUTHORIZATION, HeaderValue};
use sha2::{Digest as _, Sha256};
use tokio::sync::{Mutex as AsyncMutex, mpsc, oneshot};
use tokio_tungstenite::tungstenite::{
    Bytes, Message, client::IntoClientRequest as _, protocol::WebSocketConfig,
};

use super::{
    DEFAULT_RING_KEEPALIVE_MS, DirectReturnTicketGuard, LAYER_RANGE_RETURN_PATH,
    LAYER_RANGE_STREAM_PATH, MAX_RING_KEEPALIVE_MS, MAX_RING_WS_MESSAGE_BYTES,
    RingBinaryErrorFrame, RingFrameKind, RingKeepAliveSnapshot, RingKeepAliveTelemetry,
    RingStreamError, STRATA_SHARD_STREAM_PATH,
    codec::peek_frame_request_id,
    is_keepalive_frame,
    keepalive::{OutboundWriteCmd, run_conn_writer_loop},
    parse_ws_endpoint,
    pool_tls::{map_ws_handshake_error, open_ring_socket},
};
use crate::remote_layer_range::REMOTE_LAYER_RANGE_CONNECT_TIMEOUT;

/// Maximum concurrent in-flight multiplexed requests allowed on a single pooled WebSocket.
pub const MAX_MULTIPLEXED_IN_FLIGHT: usize = 1024;

/// Maximum queued outbound binary frames per pooled socket before applying backpressure.
const MAX_OUTBOUND_WRITER_QUEUE: usize = 256;

/// HTTP status code emitted when an active downstream ring link drops mid-request.
const STATUS_LINK_LOST: u16 = 502;

/// Maximum cached one-way error-relay callbacks retained per worker-to-worker socket.
const MAX_ERROR_RELAY_SLOTS: usize = 256;

/// Maximum pooled outbound WebSocket connections retained per [`BinaryRingWsPool`].
const MAX_POOLED_WS_CONNECTIONS: usize = 256;

/// Background tokio worker threads dedicated to synchronous-caller binary ring dispatch.
const RING_WS_DRIVER_THREADS: usize = 2;

/// Callback invoked when a downstream one-way peer responds with an immediate error frame on the
/// forward socket (for example rejecting an invalid frame before forwarding).
pub type ErrorRelayCallback = Arc<dyn Fn(RingBinaryErrorFrame) + Send + Sync>;

/// Outbound WebSocket peer connection descriptor.
#[derive(Debug, Clone)]
pub struct WsPeerTarget<'a> {
    /// Target `ws://` or `wss://` URL.
    pub ws_url: &'a str,
    /// Optional Bearer credential sent during the HTTP Upgrade handshake.
    pub bearer_token: Option<&'a str>,
    /// Optional expected 32-byte SHA-256 leaf TLS certificate digest for `wss://` peers.
    pub tls_cert_sha256: Option<[u8; 32]>,
    /// Optional human-readable downstream stage range (`"a..b"`) for link-lost attribution.
    pub stage_label: Option<(usize, usize)>,
    /// Optional per-target keep-alive override in ms (`Some(0)` disables even on shared pools).
    pub keepalive_ms: Option<u16>,
}

impl<'a> WsPeerTarget<'a> {
    /// Creates a peer descriptor for `ws_url` and optional `bearer_token`.
    #[must_use]
    pub const fn new(ws_url: &'a str, bearer_token: Option<&'a str>) -> Self {
        Self {
            ws_url,
            bearer_token,
            tls_cert_sha256: None,
            stage_label: None,
            keepalive_ms: None,
        }
    }

    /// Attaches a pinned 32-byte SHA-256 leaf TLS certificate digest.
    #[must_use]
    pub const fn with_tls_cert_sha256(mut self, digest: Option<[u8; 32]>) -> Self {
        self.tls_cert_sha256 = digest;
        self
    }

    /// Labels the target stage layer range (`start..end`) for link-lost diagnostics.
    #[must_use]
    pub const fn with_stage_range(mut self, start_layer: usize, end_layer: usize) -> Self {
        self.stage_label = Some((start_layer, end_layer));
        self
    }

    /// Overrides the active-only Wi-Fi keep-alive interval for this peer connection (`Some(0)` disables).
    #[must_use]
    pub const fn with_keepalive_ms(mut self, keepalive_ms: Option<u16>) -> Self {
        self.keepalive_ms = keepalive_ms;
        self
    }

    fn normalized_keepalive_ms(&self) -> Option<u16> {
        self.keepalive_ms.map(|ms| ms.min(MAX_RING_KEEPALIVE_MS))
    }

    fn cache_key(&self) -> PoolKey {
        let mut hasher = Sha256::new();
        if let Some(tok) = self.bearer_token {
            hasher.update([1_u8]);
            hasher.update(tok.as_bytes());
        } else {
            hasher.update([0_u8]);
        }
        let digest = hasher.finalize();
        let mut auth_fp = [0_u8; 32];
        auth_fp.copy_from_slice(&digest);
        PoolKey {
            ws_url: self.ws_url.to_owned(),
            auth_fp,
            tls_cert_fp: self.tls_cert_sha256,
            keepalive_ms: self.normalized_keepalive_ms(),
        }
    }
}

#[derive(Clone, PartialEq, Eq, Hash)]
struct PoolKey {
    ws_url: String,
    auth_fp: [u8; 32],
    tls_cert_fp: Option<[u8; 32]>,
    keepalive_ms: Option<u16>,
}

fn lock_or_recover<'a, T>(
    mutex: &'a Mutex<T>,
    label: &'static str,
) -> std::sync::MutexGuard<'a, T> {
    match mutex.lock() {
        Ok(guard) => guard,
        Err(poisoned) => {
            tracing::warn!(error = %poisoned, mutex = label, "BinaryRingWsPool mutex poisoned; recovering");
            poisoned.into_inner()
        }
    }
}

enum WaiterOutcome {
    Frame(Vec<u8>),
    ClosedAfterForwardAck,
    Err(RingStreamError),
}

struct PendingWaiter {
    tx: oneshot::Sender<WaiterOutcome>,
    direct_return_mode: bool,
    forward_acked: bool,
}

type PendingMap = HashMap<u128, PendingWaiter>;

struct RelaySlot {
    callback: ErrorRelayCallback,
    stage_label: Option<(usize, usize)>,
}

#[derive(Default)]
struct ErrorRelayTable {
    order: VecDeque<u128>,
    callbacks: HashMap<u128, RelaySlot>,
}

impl ErrorRelayTable {
    fn insert(
        &mut self,
        request_id: u128,
        callback: ErrorRelayCallback,
        stage_label: Option<(usize, usize)>,
    ) {
        if !self.callbacks.contains_key(&request_id) {
            while self.order.len() >= MAX_ERROR_RELAY_SLOTS {
                if let Some(evicted) = self.order.pop_front() {
                    self.callbacks.remove(&evicted);
                }
            }
            self.order.push_back(request_id);
        }
        self.callbacks.insert(
            request_id,
            RelaySlot {
                callback,
                stage_label,
            },
        );
    }

    fn take(&mut self, request_id: u128) -> Option<ErrorRelayCallback> {
        self.callbacks.remove(&request_id).map(|slot| slot.callback)
    }

    fn drain_all(&mut self) -> Vec<(u128, RelaySlot)> {
        self.order.clear();
        self.callbacks.drain().collect()
    }
}

struct PooledWsConn {
    ws_url: String,
    alive: Arc<AtomicBool>,
    writer_tx: mpsc::Sender<OutboundWriteCmd>,
    pending: Arc<Mutex<PendingMap>>,
    error_relays: Arc<Mutex<ErrorRelayTable>>,
}

struct ConnWaiterGuard {
    pending: Arc<Mutex<PendingMap>>,
    request_id: u128,
    rx: Option<oneshot::Receiver<WaiterOutcome>>,
    disarmed: bool,
}

impl ConnWaiterGuard {
    async fn recv_outcome(&mut self, ws_url: &str) -> WaiterOutcome {
        let Some(rx) = self.rx.as_mut() else {
            return WaiterOutcome::Err(RingStreamError::Transport {
                url: ws_url.to_owned(),
                reason: "connection waiter polled after completion".to_owned(),
            });
        };
        let res = rx.await;
        self.rx = None;
        self.disarmed = true;
        match res {
            Ok(outcome) => outcome,
            Err(err) => WaiterOutcome::Err(RingStreamError::Transport {
                url: ws_url.to_owned(),
                reason: format!("ring WebSocket closed before replying: {err}"),
            }),
        }
    }

    async fn recv(&mut self, ws_url: &str) -> Result<Vec<u8>, RingStreamError> {
        match self.recv_outcome(ws_url).await {
            WaiterOutcome::Frame(bytes) => Ok(bytes),
            WaiterOutcome::Err(err) => Err(err),
            WaiterOutcome::ClosedAfterForwardAck => Err(RingStreamError::Transport {
                url: ws_url.to_owned(),
                reason: "ring WebSocket closed before multiplexed result arrived".to_owned(),
            }),
        }
    }
}

impl Drop for ConnWaiterGuard {
    fn drop(&mut self) {
        if !self.disarmed {
            lock_or_recover(&self.pending, "pending").remove(&self.request_id);
        }
    }
}

impl PooledWsConn {
    fn is_alive(&self) -> bool {
        self.alive.load(Ordering::Acquire)
    }

    fn register_waiter(
        &self,
        request_id: u128,
        direct_return_mode: bool,
    ) -> Result<ConnWaiterGuard, RingStreamError> {
        if !self.is_alive() {
            return Err(RingStreamError::Transport {
                url: self.ws_url.clone(),
                reason: "pooled WebSocket connection is closed".to_owned(),
            });
        }
        let (tx, rx) = oneshot::channel();
        let mut guard = lock_or_recover(&self.pending, "pending");
        if guard.len() >= MAX_MULTIPLEXED_IN_FLIGHT && !guard.contains_key(&request_id) {
            return Err(RingStreamError::CapacityExceeded {
                max_pending: MAX_MULTIPLEXED_IN_FLIGHT,
            });
        }
        guard.insert(
            request_id,
            PendingWaiter {
                tx,
                direct_return_mode,
                forward_acked: false,
            },
        );
        drop(guard);
        Ok(ConnWaiterGuard {
            pending: Arc::clone(&self.pending),
            request_id,
            rx: Some(rx),
            disarmed: false,
        })
    }

    fn register_error_relay(
        &self,
        request_id: u128,
        cb: ErrorRelayCallback,
        stage_label: Option<(usize, usize)>,
    ) {
        lock_or_recover(&self.error_relays, "error_relays").insert(request_id, cb, stage_label);
    }

    fn take_error_relay(&self, request_id: u128) -> Option<ErrorRelayCallback> {
        lock_or_recover(&self.error_relays, "error_relays").take(request_id)
    }

    async fn write_binary(&self, frame_bytes: Bytes) -> Result<(), RingStreamError> {
        let (ack_tx, ack_rx) = oneshot::channel();
        self.writer_tx
            .send(OutboundWriteCmd {
                frame_bytes,
                ack: ack_tx,
            })
            .await
            .map_err(|_closed| {
                self.alive.store(false, Ordering::Release);
                RingStreamError::Transport {
                    url: self.ws_url.clone(),
                    reason: "WebSocket writer task closed".to_owned(),
                }
            })?;
        ack_rx.await.map_err(|err| {
            self.alive.store(false, Ordering::Release);
            RingStreamError::Transport {
                url: self.ws_url.clone(),
                reason: format!("WebSocket writer stopped before flush: {err}"),
            }
        })?
    }
}

type PeerSlot = Arc<AsyncMutex<Option<Arc<PooledWsConn>>>>;

/// Persistent `.tcp_nodelay(true)` outbound binary WebSocket pool keyed by
/// `(ws_url, auth_fingerprint, tls_cert_fingerprint)` with active-only Wi-Fi keep-alive.
pub struct BinaryRingWsPool {
    slots: Mutex<HashMap<PoolKey, PeerSlot>>,
    keepalive_ms: Arc<AtomicU16>,
    keepalive_telemetry: Arc<RingKeepAliveTelemetry>,
}

impl std::fmt::Debug for BinaryRingWsPool {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("BinaryRingWsPool")
            .field("keepalive_ms", &self.keepalive_ms())
            .finish_non_exhaustive()
    }
}

impl Default for BinaryRingWsPool {
    fn default() -> Self {
        Self::new()
    }
}

impl BinaryRingWsPool {
    /// Creates an empty [`BinaryRingWsPool`] with the default active `8 ms` keep-alive interval.
    #[must_use]
    pub fn new() -> Self {
        Self::with_keepalive_ms(DEFAULT_RING_KEEPALIVE_MS)
    }

    /// Creates an empty [`BinaryRingWsPool`] with `keepalive_ms` (`0` disables, capped at `1000`).
    #[must_use]
    pub fn with_keepalive_ms(keepalive_ms: u16) -> Self {
        Self {
            slots: Mutex::new(HashMap::new()),
            keepalive_ms: Arc::new(AtomicU16::new(keepalive_ms.min(MAX_RING_KEEPALIVE_MS))),
            keepalive_telemetry: Arc::new(RingKeepAliveTelemetry::new()),
        }
    }

    /// Updates the active-only Wi-Fi keep-alive interval in ms (`0` disables, capped at `1000`).
    pub fn set_keepalive_ms(&self, keepalive_ms: u16) {
        self.keepalive_ms
            .store(keepalive_ms.min(MAX_RING_KEEPALIVE_MS), Ordering::Relaxed);
    }

    /// Configured active-only Wi-Fi keep-alive interval in milliseconds (`0` = disabled).
    #[must_use]
    pub fn keepalive_ms(&self) -> u16 {
        self.keepalive_ms.load(Ordering::Relaxed)
    }

    /// Returns an atomic snapshot of active keep-alive frames sent/received across this pool.
    #[must_use]
    pub fn keepalive_snapshot(&self) -> RingKeepAliveSnapshot {
        self.keepalive_telemetry.snapshot()
    }

    fn slot_for_key(&self, key: PoolKey) -> PeerSlot {
        let mut guard = lock_or_recover(&self.slots, "slots");
        if let Some(existing) = guard.get(&key) {
            return Arc::clone(existing);
        }
        if guard.len() >= MAX_POOLED_WS_CONNECTIONS {
            guard.retain(|_k, slot| {
                slot.try_lock()
                    .map_or(true, |opt| opt.as_ref().is_some_and(|c| c.is_alive()))
            });
            if guard.len() >= MAX_POOLED_WS_CONNECTIONS
                && let Some(evict) = guard.keys().next().cloned()
            {
                guard.remove(&evict);
            }
        }
        let slot = Arc::new(AsyncMutex::new(None));
        guard.insert(key, Arc::clone(&slot));
        slot
    }

    async fn get_or_connect(
        &self,
        peer: &WsPeerTarget<'_>,
        force_reconnect: bool,
    ) -> Result<Arc<PooledWsConn>, RingStreamError> {
        let slot = self.slot_for_key(peer.cache_key());
        let mut guard = slot.lock().await;
        if !force_reconnect
            && let Some(ref existing) = *guard
            && existing.is_alive()
        {
            return Ok(Arc::clone(existing));
        }
        let conn_keepalive_ms = match peer.normalized_keepalive_ms() {
            Some(ms) => Arc::new(AtomicU16::new(ms)),
            None => Arc::clone(&self.keepalive_ms),
        };
        let fresh = Arc::new(
            connect_pooled_ws(
                peer,
                conn_keepalive_ms,
                Arc::clone(&self.keepalive_telemetry),
            )
            .await?,
        );
        *guard = Some(Arc::clone(&fresh));
        drop(guard);
        Ok(fresh)
    }

    async fn evict_if_same(&self, key: &PoolKey, failed: &Arc<PooledWsConn>) {
        let slot = self.slot_for_key(key.clone());
        let mut guard = slot.lock().await;
        let matches = guard.as_ref().is_some_and(|cur| Arc::ptr_eq(cur, failed));
        if matches {
            *guard = None;
        }
    }

    /// Writes `frame_bytes` onto a persistent `.tcp_nodelay(true)` binary WebSocket to `peer`
    /// and returns immediately once flushed (auto-reconnecting once if a cached idle socket closed).
    ///
    /// # Errors
    /// Returns [`RingStreamError`] on invalid URL, rejected upgrade, or reconnect send failure.
    pub async fn send_one_way(
        &self,
        peer: &WsPeerTarget<'_>,
        frame_bytes: Vec<u8>,
    ) -> Result<(), RingStreamError> {
        self.send_one_way_with_error_relay(peer, frame_bytes, None)
            .await
    }

    /// Writes `frame_bytes` one-way onto a persistent socket to `peer`, optionally registering an
    /// immediate-error callback for `request_id` if the neighbor answers with `RingBinaryErrorFrame`.
    ///
    /// # Errors
    /// Returns [`RingStreamError`] on invalid URL, rejected upgrade, or reconnect send failure.
    pub async fn send_one_way_with_error_relay(
        &self,
        peer: &WsPeerTarget<'_>,
        frame_bytes: Vec<u8>,
        relay: Option<(u128, ErrorRelayCallback)>,
    ) -> Result<(), RingStreamError> {
        let frame_bytes = Bytes::from(frame_bytes);
        let key = peer.cache_key();
        let conn = self.get_or_connect(peer, false).await?;
        if let Some((req_id, ref cb)) = relay {
            conn.register_error_relay(req_id, Arc::clone(cb), peer.stage_label);
        }
        match conn.write_binary(frame_bytes.clone()).await {
            Ok(()) => Ok(()),
            Err(first_err) => {
                if let Some((req_id, _)) = relay {
                    drop(conn.take_error_relay(req_id));
                }
                tracing::debug!(
                    url = %peer.ws_url,
                    error = %first_err,
                    "Cached ring WebSocket closed on one-way write; reconnecting once"
                );
                self.evict_if_same(&key, &conn).await;
                let retry_conn = self.get_or_connect(peer, true).await?;
                let retry_req_id = if let Some((req_id, cb)) = relay {
                    retry_conn.register_error_relay(req_id, cb, peer.stage_label);
                    Some(req_id)
                } else {
                    None
                };
                if let Err(retry_err) = retry_conn.write_binary(frame_bytes).await {
                    if let Some(req_id) = retry_req_id {
                        drop(retry_conn.take_error_relay(req_id));
                    }
                    return Err(retry_err);
                }
                Ok(())
            }
        }
    }

    /// Sends `frame_bytes` over a persistent multiplexed WebSocket and awaits the matching
    /// `Result` or `Error` frame correlated by `request_id`.
    ///
    /// # Errors
    /// Returns [`RingStreamError`] on transport, upgrade, peer error, or `timeout` expiration.
    pub async fn request_multiplexed(
        &self,
        peer: &WsPeerTarget<'_>,
        request_id: u128,
        frame_bytes: Vec<u8>,
        timeout: Duration,
    ) -> Result<Vec<u8>, RingStreamError> {
        let frame_bytes = Bytes::from(frame_bytes);
        let key = peer.cache_key();
        let mut conn = self.get_or_connect(peer, false).await?;
        let mut waiter = conn.register_waiter(request_id, false)?;
        if let Err(send_err) = conn.write_binary(frame_bytes.clone()).await {
            drop(waiter);
            tracing::debug!(
                url = %peer.ws_url,
                error = %send_err,
                "Cached ring WebSocket closed before multiplexed send; reconnecting once"
            );
            self.evict_if_same(&key, &conn).await;
            conn = self.get_or_connect(peer, true).await?;
            waiter = conn.register_waiter(request_id, false)?;
            conn.write_binary(frame_bytes).await?;
        }
        let elapsed_ms = timeout
            .as_secs()
            .saturating_mul(1_000)
            .saturating_add(u64::from(timeout.subsec_millis()));
        tokio::time::timeout(timeout, waiter.recv(peer.ws_url))
            .await
            .map_err(|_elapsed| RingStreamError::Timeout {
                url: peer.ws_url.to_owned(),
                elapsed_ms,
            })?
    }

    /// Sends a one-way `direct_return` frame to `peer` (`Phone 1`) and races the 1-hop tail
    /// delivery on `return_guard` against any immediate rejection frame from `Phone 1`.
    ///
    /// # Errors
    /// Returns [`RingStreamError`] on send error, peer/tail error frame, or `timeout` expiration.
    pub async fn send_one_way_await_return(
        &self,
        peer: &WsPeerTarget<'_>,
        frame_bytes: Vec<u8>,
        mut return_guard: DirectReturnTicketGuard,
        timeout: Duration,
    ) -> Result<Vec<u8>, RingStreamError> {
        let mut inflight = self
            .enqueue_one_way_for_return(peer, frame_bytes, &return_guard)
            .await?;
        await_direct_or_first_hop(peer.ws_url, &mut return_guard, &mut inflight, timeout).await
    }

    /// Streams an ordered batch of one-way `direct_return` micro-batch frames onto `peer` back to
    /// back WITHOUT awaiting intermediate completion between sends, then collects all direct-return
    /// frames in exact input order — overlapping execution across every phone in the ring.
    ///
    /// # Errors
    /// Returns the first [`RingStreamError`] encountered across submission or direct-return collection.
    pub async fn pipeline_one_way_batch(
        &self,
        peer: &WsPeerTarget<'_>,
        batch: Vec<(Vec<u8>, DirectReturnTicketGuard)>,
        timeout: Duration,
    ) -> Result<Vec<Vec<u8>>, RingStreamError> {
        let mut pending = Vec::with_capacity(batch.len());
        for (frame_bytes, ticket_guard) in batch {
            let conn_waiter = self
                .enqueue_one_way_for_return(peer, frame_bytes, &ticket_guard)
                .await?;
            pending.push((ticket_guard, conn_waiter));
        }
        let mut results = Vec::with_capacity(pending.len());
        for (mut ticket_guard, mut conn_waiter) in pending {
            let frame = await_direct_or_first_hop(
                peer.ws_url,
                &mut ticket_guard,
                &mut conn_waiter,
                timeout,
            )
            .await?;
            results.push(frame);
        }
        Ok(results)
    }

    /// Streams ordered one-way `direct_return` micro-batch frames from `rx` onto `peer` as soon as
    /// each upstream stage finishes, maintaining up to `max_in_flight` concurrent frames on the
    /// ring while returning decoded direct-return payloads in exact input order.
    ///
    /// # Errors
    /// Returns the first [`RingStreamError`] encountered across submission or direct-return collection.
    pub async fn pipeline_one_way_stream(
        &self,
        peer: &WsPeerTarget<'_>,
        mut rx: mpsc::Receiver<Result<(Vec<u8>, DirectReturnTicketGuard), RingStreamError>>,
        max_in_flight: usize,
        timeout: Duration,
    ) -> Result<Vec<Vec<u8>>, RingStreamError> {
        let window_cap = max_in_flight.max(1);
        let mut pending: VecDeque<(DirectReturnTicketGuard, ConnWaiterGuard)> =
            VecDeque::with_capacity(window_cap);
        let mut results = Vec::new();
        while let Some(item) = rx.recv().await {
            let (frame_bytes, ticket_guard) = item?;
            let conn_waiter = self
                .enqueue_one_way_for_return(peer, frame_bytes, &ticket_guard)
                .await?;
            pending.push_back((ticket_guard, conn_waiter));
            if pending.len() >= window_cap
                && let Some((mut oldest_guard, mut oldest_waiter)) = pending.pop_front()
            {
                let frame = await_direct_or_first_hop(
                    peer.ws_url,
                    &mut oldest_guard,
                    &mut oldest_waiter,
                    timeout,
                )
                .await?;
                results.push(frame);
            }
        }
        while let Some((mut ticket_guard, mut conn_waiter)) = pending.pop_front() {
            let frame = await_direct_or_first_hop(
                peer.ws_url,
                &mut ticket_guard,
                &mut conn_waiter,
                timeout,
            )
            .await?;
            results.push(frame);
        }
        Ok(results)
    }

    async fn enqueue_one_way_for_return(
        &self,
        peer: &WsPeerTarget<'_>,
        frame_bytes: Vec<u8>,
        return_guard: &DirectReturnTicketGuard,
    ) -> Result<ConnWaiterGuard, RingStreamError> {
        let frame_bytes = Bytes::from(frame_bytes);
        let request_id = return_guard.request_id();
        let key = peer.cache_key();
        let mut conn = self.get_or_connect(peer, false).await?;
        let mut waiter = conn.register_waiter(request_id, true)?;
        if let Err(send_err) = conn.write_binary(frame_bytes.clone()).await {
            drop(waiter);
            tracing::debug!(
                url = %peer.ws_url,
                error = %send_err,
                "Cached ring WebSocket closed before one-way direct send; reconnecting once"
            );
            self.evict_if_same(&key, &conn).await;
            conn = self.get_or_connect(peer, true).await?;
            waiter = conn.register_waiter(request_id, true)?;
            conn.write_binary(frame_bytes).await?;
        }
        Ok(waiter)
    }
}

async fn await_direct_or_first_hop(
    ws_url: &str,
    return_guard: &mut DirectReturnTicketGuard,
    conn_waiter: &mut ConnWaiterGuard,
    timeout: Duration,
) -> Result<Vec<u8>, RingStreamError> {
    let elapsed_ms = timeout
        .as_secs()
        .saturating_mul(1_000)
        .saturating_add(u64::from(timeout.subsec_millis()));
    let race = async {
        tokio::select! {
            direct = return_guard.recv() => direct,
            first_hop = conn_waiter.recv_outcome(ws_url) => {
                match first_hop {
                    WaiterOutcome::Frame(frame) => Ok(frame),
                    WaiterOutcome::ClosedAfterForwardAck => return_guard.recv().await,
                    WaiterOutcome::Err(sock_err) => {
                        if let Some(ready) = return_guard.try_recv() {
                            return ready;
                        }
                        Err(sock_err)
                    }
                }
            }
        }
    };
    tokio::time::timeout(timeout, race)
        .await
        .map_err(|_elapsed| RingStreamError::Timeout {
            url: ws_url.to_owned(),
            elapsed_ms,
        })?
}

async fn connect_pooled_ws(
    peer: &WsPeerTarget<'_>,
    keepalive_ms: Arc<AtomicU16>,
    keepalive_telemetry: Arc<RingKeepAliveTelemetry>,
) -> Result<PooledWsConn, RingStreamError> {
    let parsed = parse_ws_endpoint(peer.ws_url)?;
    if let Some(tok) = peer.bearer_token
        && !tok.trim().is_empty()
        && !parsed.tls
        && !parsed.is_loopback()
    {
        return Err(RingStreamError::InvalidUrl {
            url: peer.ws_url.to_owned(),
            reason:
                "refusing to send Authorization: Bearer over cleartext ws:// to non-loopback host"
                    .to_owned(),
        });
    }
    let mut request =
        peer.ws_url
            .into_client_request()
            .map_err(|err| RingStreamError::InvalidUrl {
                url: peer.ws_url.to_owned(),
                reason: format!("WebSocket request build failed: {err}"),
            })?;
    if let Some(tok) = peer.bearer_token {
        let trimmed = tok.trim();
        if !trimmed.is_empty() {
            let mut val = HeaderValue::from_str(&format!("Bearer {trimmed}")).map_err(|err| {
                RingStreamError::InvalidUrl {
                    url: peer.ws_url.to_owned(),
                    reason: format!("invalid Bearer token header: {err}"),
                }
            })?;
            val.set_sensitive(true);
            request.headers_mut().insert(AUTHORIZATION, val);
        }
    }

    let socket = open_ring_socket(&parsed, peer.ws_url, peer.tls_cert_sha256).await?;
    let ws_cfg = WebSocketConfig::default()
        .max_message_size(Some(MAX_RING_WS_MESSAGE_BYTES))
        .max_frame_size(Some(MAX_RING_WS_MESSAGE_BYTES));
    let (ws_stream, _resp) = tokio::time::timeout(
        REMOTE_LAYER_RANGE_CONNECT_TIMEOUT,
        tokio_tungstenite::client_async_with_config(request, socket, Some(ws_cfg)),
    )
    .await
    .map_err(|_elapsed| RingStreamError::Transport {
        url: peer.ws_url.to_owned(),
        reason: "WebSocket HTTP upgrade timed out".to_owned(),
    })?
    .map_err(|err| map_ws_handshake_error(peer.ws_url, err))?;

    let (sink, mut stream) = ws_stream.split();
    let alive = Arc::new(AtomicBool::new(true));
    let pending: Arc<Mutex<PendingMap>> = Arc::new(Mutex::new(HashMap::new()));
    let error_relays: Arc<Mutex<ErrorRelayTable>> =
        Arc::new(Mutex::new(ErrorRelayTable::default()));

    let keepalive_eligible = matches!(
        parsed.path.as_str(),
        LAYER_RANGE_STREAM_PATH | LAYER_RANGE_RETURN_PATH | STRATA_SHARD_STREAM_PATH
    );
    let (writer_tx, writer_rx) = mpsc::channel(MAX_OUTBOUND_WRITER_QUEUE);
    tokio::spawn(run_conn_writer_loop(
        sink,
        writer_rx,
        peer.ws_url.to_owned(),
        Arc::clone(&alive),
        keepalive_eligible,
        keepalive_ms,
        Arc::clone(&keepalive_telemetry),
    ));

    let alive_r = Arc::clone(&alive);
    let pending_r = Arc::clone(&pending);
    let relays_r = Arc::clone(&error_relays);
    let url_r = peer.ws_url.to_owned();
    tokio::spawn(async move {
        let close_reason = loop {
            match stream.next().await {
                Some(Ok(Message::Binary(bytes))) => {
                    if is_keepalive_frame(&bytes) {
                        keepalive_telemetry.record_received();
                        continue;
                    }
                    keepalive_telemetry.touch_rx();
                    dispatch_inbound_binary(&pending_r, &relays_r, bytes.to_vec());
                }
                Some(Ok(
                    Message::Ping(_) | Message::Pong(_) | Message::Text(_) | Message::Frame(_),
                )) => {}
                Some(Ok(Message::Close(frame))) => {
                    break frame.map_or_else(
                        || "peer sent WebSocket Close".to_owned(),
                        |cf| format!("peer closed WebSocket ({}): {}", cf.code, cf.reason),
                    );
                }
                Some(Err(err)) => break format!("WebSocket read error: {err}"),
                None => break "WebSocket stream ended".to_owned(),
            }
        };
        alive_r.store(false, Ordering::Release);
        fail_all_pending(&pending_r, &relays_r, &url_r, &close_reason);
    });

    Ok(PooledWsConn {
        ws_url: peer.ws_url.to_owned(),
        alive,
        writer_tx,
        pending,
        error_relays,
    })
}

fn dispatch_inbound_binary(
    pending: &Mutex<PendingMap>,
    relays: &Mutex<ErrorRelayTable>,
    raw: Vec<u8>,
) {
    let (kind, request_id) = match peek_frame_request_id(&raw) {
        Ok(pair) => pair,
        Err(err) => {
            tracing::warn!(error = %err, "Dropping malformed inbound FLMR frame on pooled client");
            return;
        }
    };
    if matches!(
        kind,
        RingFrameKind::LayerRangeForwardAck | RingFrameKind::StrataForwardAck
    ) {
        let mut p_guard = lock_or_recover(pending, "pending");
        if let Some(entry) = p_guard.get_mut(&request_id)
            && entry.direct_return_mode
        {
            entry.forward_acked = true;
            return;
        }
        drop(p_guard);
        drop(lock_or_recover(relays, "error_relays").take(request_id));
        return;
    }
    let entry = lock_or_recover(pending, "pending").remove(&request_id);
    if let Some(waiter) = entry {
        let outcome = if kind == RingFrameKind::Error {
            match RingBinaryErrorFrame::decode(&raw) {
                Ok(ef) => WaiterOutcome::Err(RingStreamError::PeerError {
                    status_code: ef.status_code,
                    message: ef.message,
                }),
                Err(err) => WaiterOutcome::Err(err),
            }
        } else {
            WaiterOutcome::Frame(raw)
        };
        if let Err(_dropped) = waiter.tx.send(outcome) {
            tracing::trace!(
                request_id = format_args!("{request_id:#034x}"),
                "Multiplexed ring waiter dropped before reply arrived"
            );
        }
        return;
    }
    if kind == RingFrameKind::Error
        && let Some(callback) = lock_or_recover(relays, "error_relays").take(request_id)
    {
        match RingBinaryErrorFrame::decode(&raw) {
            Ok(err_frame) => callback(err_frame),
            Err(err) => tracing::warn!(error = %err, "Malformed downstream error frame"),
        }
    }
}

fn fail_all_pending(
    pending: &Mutex<PendingMap>,
    relays: &Mutex<ErrorRelayTable>,
    ws_url: &str,
    reason: &str,
) {
    let drained: Vec<PendingWaiter> = lock_or_recover(pending, "pending")
        .drain()
        .map(|(_id, w)| w)
        .collect();
    for waiter in drained {
        let outcome = if waiter.direct_return_mode && waiter.forward_acked {
            WaiterOutcome::ClosedAfterForwardAck
        } else {
            WaiterOutcome::Err(RingStreamError::Transport {
                url: ws_url.to_owned(),
                reason: format!("ring link lost on '{ws_url}': {reason}"),
            })
        };
        if let Err(_dropped) = waiter.tx.send(outcome) {
            tracing::trace!("Pending ring waiter already dropped on socket close");
        }
    }
    let orphaned_relays = lock_or_recover(relays, "error_relays").drain_all();
    for (request_id, slot) in orphaned_relays {
        let message = match slot.stage_label {
            Some((a, b)) => format!("ring link lost to downstream stage {a}..{b}: {reason}"),
            None => format!("ring link lost to downstream stage '{ws_url}': {reason}"),
        };
        (slot.callback)(RingBinaryErrorFrame {
            request_id,
            return_ticket: 0,
            status_code: STATUS_LINK_LOST,
            message,
        });
    }
}

/// Returns the process-wide shared [`BinaryRingWsPool`].
#[must_use]
pub fn global_binary_ring_pool() -> &'static Arc<BinaryRingWsPool> {
    static POOL: OnceLock<Arc<BinaryRingWsPool>> = OnceLock::new();
    POOL.get_or_init(|| Arc::new(BinaryRingWsPool::new()))
}

pub(super) fn ring_ws_runtime_handle() -> Result<tokio::runtime::Handle, RingStreamError> {
    static RUNTIME: OnceLock<Result<tokio::runtime::Runtime, String>> = OnceLock::new();
    let init = RUNTIME.get_or_init(|| {
        tokio::runtime::Builder::new_multi_thread()
            .worker_threads(RING_WS_DRIVER_THREADS)
            .thread_name("flm-ring-ws")
            .enable_all()
            .build()
            .map_err(|err| format!("failed creating background binary ring WS runtime: {err}"))
    });
    match init {
        Ok(rt) => Ok(rt.handle().clone()),
        Err(msg) => Err(RingStreamError::Transport {
            url: "flm-ring-ws".to_owned(),
            reason: msg.clone(),
        }),
    }
}

/// Spawns a background future onto the dedicated binary ring WebSocket runtime.
///
/// # Errors
/// Returns [`RingStreamError::Transport`] if the background runtime failed to initialize.
pub fn spawn_on_ring_ws<F>(fut: F) -> Result<(), RingStreamError>
where
    F: Future<Output = ()> + Send + 'static,
{
    let handle = ring_ws_runtime_handle()?;
    handle.spawn(fut);
    Ok(())
}

/// Executes `fut` on the dedicated binary ring WebSocket runtime and blocks the calling OS thread
/// on a bounded oneshot channel (safe from both plain threads and `tokio::task::spawn_blocking`).
///
/// # Errors
/// Returns [`RingStreamError::Transport`] if the runtime failed or the spawned task aborted.
pub fn block_on_ring_ws<F, T>(fut: F) -> Result<T, RingStreamError>
where
    F: Future<Output = Result<T, RingStreamError>> + Send + 'static,
    T: Send + 'static,
{
    let handle = ring_ws_runtime_handle()?;
    let (tx, rx) = std::sync::mpsc::sync_channel(1);
    handle.spawn(async move {
        let out = fut.await;
        if let Err(err) = tx.send(out) {
            tracing::trace!(error = %err, "Synchronous ring WS caller dropped result receiver");
        }
    });
    rx.recv().map_err(|err| RingStreamError::Transport {
        url: "flm-ring-ws".to_owned(),
        reason: format!("binary ring WS task terminated unexpectedly: {err}"),
    })?
}
