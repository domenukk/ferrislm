//! Capability-guarded [`DirectReturnRegistry`] and authenticated [`LocalDirectReturnListener`]
//! enabling 1-hop `Tail Phone (N-1) -> Head Phone (0)` activation delivery.

use std::{
    collections::HashMap,
    net::{IpAddr, Ipv4Addr, SocketAddr, UdpSocket},
    sync::{
        Arc, Mutex,
        atomic::{AtomicU64, Ordering},
    },
};

use futures::{SinkExt as _, StreamExt as _};
use http::header::AUTHORIZATION;
use ring::rand::{SecureRandom as _, SystemRandom};
use tokio::{
    net::{TcpListener, TcpStream},
    sync::{oneshot, watch},
};
use tokio_tungstenite::tungstenite::{
    Message,
    handshake::server::{Callback, ErrorResponse, Request, Response},
    protocol::WebSocketConfig,
};

use super::{
    LAYER_RANGE_RETURN_PATH, MAX_RING_WS_MESSAGE_BYTES, RingBinaryErrorFrame, RingFrameKind,
    RingKeepAliveSnapshot, RingKeepAliveTelemetry, RingStreamError, codec::peek_return_envelope,
    constant_time_eq_bytes, constant_time_eq_u128, generate_capability_u128, is_keepalive_frame,
    parse_ws_endpoint, pool::ring_ws_runtime_handle,
};

/// Default upper bound on simultaneous in-flight direct-return entries per head (`1024`).
pub const DEFAULT_MAX_PENDING_RETURNS: usize = 1024;

const BEARER_PREFIX_LEN: usize = 7;
const LISTENER_TOKEN_BYTES: usize = 32;
const HEX_DIGITS: [u8; 16] = *b"0123456789abcdef";
const STATUS_UNAUTHORIZED: u16 = 401;
const STATUS_FORBIDDEN: u16 = 403;
const STATUS_NOT_FOUND: u16 = 404;
const STATUS_BAD_REQUEST: u16 = 400;

struct PendingReturn {
    expected_ticket: u128,
    sender: oneshot::Sender<Result<Vec<u8>, RingStreamError>>,
}

/// Bounded thread-safe registry pairing in-flight `request_id`s with constant-time verified
/// single-use 128-bit `return_ticket` capabilities on `Phone 0`.
pub struct DirectReturnRegistry {
    max_pending: usize,
    pending: Mutex<HashMap<u128, PendingReturn>>,
    delivered_frames: AtomicU64,
    rejected_tickets: AtomicU64,
    keepalive: RingKeepAliveTelemetry,
}

impl std::fmt::Debug for DirectReturnRegistry {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DirectReturnRegistry")
            .field("max_pending", &self.max_pending)
            .field("pending_len", &self.pending_len())
            .field("delivered_frames", &self.delivered_frames())
            .field("rejected_tickets", &self.rejected_tickets())
            .finish_non_exhaustive()
    }
}

impl Default for DirectReturnRegistry {
    fn default() -> Self {
        Self::new(DEFAULT_MAX_PENDING_RETURNS)
    }
}

impl DirectReturnRegistry {
    /// Creates a bounded [`DirectReturnRegistry`] accepting at most `max_pending.max(1)` entries.
    #[must_use]
    pub fn new(max_pending: usize) -> Self {
        let cap = max_pending.max(1);
        Self {
            max_pending: cap,
            pending: Mutex::new(HashMap::with_capacity(cap.min(64))),
            delivered_frames: AtomicU64::new(0),
            rejected_tickets: AtomicU64::new(0),
            keepalive: RingKeepAliveTelemetry::new(),
        }
    }

    /// Records an inbound 6-byte `KeepAlive` on the return channel and refreshes `last_rx_epoch_ms`.
    pub fn record_keepalive_received(&self) {
        self.keepalive.record_received();
    }

    /// Snapshot of inbound keep-alive frames and `last_rx_epoch_ms` on this return channel.
    #[must_use]
    pub fn keepalive_snapshot(&self) -> RingKeepAliveSnapshot {
        self.keepalive.snapshot()
    }

    /// Number of currently awaiting in-flight requests.
    #[must_use]
    pub fn pending_len(&self) -> usize {
        match self.pending.lock() {
            Ok(guard) => guard.len(),
            Err(poisoned) => {
                tracing::warn!(error = %poisoned, "DirectReturnRegistry mutex poisoned in pending_len");
                poisoned.into_inner().len()
            }
        }
    }

    /// Total authenticated tail frames delivered to awaiting callers.
    #[must_use]
    pub fn delivered_frames(&self) -> u64 {
        self.delivered_frames.load(Ordering::Relaxed)
    }

    /// Total frames rejected due to unknown `request_id` or forged `return_ticket`.
    #[must_use]
    pub fn rejected_tickets(&self) -> u64 {
        self.rejected_tickets.load(Ordering::Relaxed)
    }

    /// Registers `request_id` with a fresh cryptographic 128-bit single-use `return_ticket`,
    /// returning an RAII [`DirectReturnTicketGuard`] that auto-cleans the slot on timeout or drop.
    ///
    /// # Errors
    /// Returns [`RingStreamError::CapacityExceeded`] when `max_pending` is reached, or
    /// [`RingStreamError::Transport`] on CSPRNG failure.
    pub fn register(
        self: &Arc<Self>,
        request_id: u128,
    ) -> Result<DirectReturnTicketGuard, RingStreamError> {
        let ticket = generate_capability_u128()?;
        let (tx, rx) = oneshot::channel();
        let mut guard = match self.pending.lock() {
            Ok(g) => g,
            Err(poisoned) => {
                tracing::warn!(error = %poisoned, "DirectReturnRegistry mutex poisoned in register");
                poisoned.into_inner()
            }
        };
        if guard.len() >= self.max_pending && !guard.contains_key(&request_id) {
            return Err(RingStreamError::CapacityExceeded {
                max_pending: self.max_pending,
            });
        }
        guard.insert(
            request_id,
            PendingReturn {
                expected_ticket: ticket,
                sender: tx,
            },
        );
        drop(guard);
        Ok(DirectReturnTicketGuard {
            registry: Arc::clone(self),
            request_id,
            return_ticket: ticket,
            rx: Some(rx),
            completed: false,
        })
    }

    /// Verifies `raw_frame`'s 128-bit `return_ticket` in constant time and wakes the caller
    /// awaiting `request_id`.
    ///
    /// A forged ticket NEVER evicts the legitimate pending entry, preventing request-spoofing `DoS`.
    ///
    /// # Errors
    /// Returns [`RingStreamError::Codec`] for invalid/non-return frames or
    /// [`RingStreamError::TicketMismatch`] when `request_id` is absent or the ticket is forged.
    pub fn deliver_frame(&self, raw_frame: Vec<u8>) -> Result<(), RingStreamError> {
        if is_keepalive_frame(&raw_frame) {
            self.keepalive.record_received();
            return Ok(());
        }
        self.keepalive.touch_rx();
        let (kind, request_id, presented_ticket) = peek_return_envelope(&raw_frame)?;
        let outcome = if kind == RingFrameKind::Error {
            let err_frame = RingBinaryErrorFrame::decode(&raw_frame)?;
            Err(RingStreamError::PeerError {
                status_code: err_frame.status_code,
                message: err_frame.message,
            })
        } else {
            Ok(raw_frame)
        };

        let mut guard = match self.pending.lock() {
            Ok(g) => g,
            Err(poisoned) => {
                tracing::warn!(error = %poisoned, "DirectReturnRegistry mutex poisoned in deliver_frame");
                poisoned.into_inner()
            }
        };
        let ticket_ok = guard
            .get(&request_id)
            .is_some_and(|slot| constant_time_eq_u128(slot.expected_ticket, presented_ticket));
        if !ticket_ok {
            drop(guard);
            self.rejected_tickets.fetch_add(1, Ordering::Relaxed);
            return Err(RingStreamError::TicketMismatch { request_id });
        }
        let Some(entry) = guard.remove(&request_id) else {
            drop(guard);
            self.rejected_tickets.fetch_add(1, Ordering::Relaxed);
            return Err(RingStreamError::TicketMismatch { request_id });
        };
        drop(guard);
        self.delivered_frames.fetch_add(1, Ordering::Relaxed);
        if let Err(_closed) = entry.sender.send(outcome) {
            tracing::debug!(
                request_id = format_args!("{request_id:#034x}"),
                "Direct-return caller dropped receiver before delivery"
            );
        }
        Ok(())
    }

    fn remove_pending(&self, request_id: u128) {
        let mut guard = match self.pending.lock() {
            Ok(g) => g,
            Err(poisoned) => {
                tracing::warn!(error = %poisoned, "DirectReturnRegistry mutex poisoned in remove");
                poisoned.into_inner()
            }
        };
        guard.remove(&request_id);
    }
}

/// RAII handle for a single pending direct-return registration; removes the slot if dropped early.
#[derive(Debug)]
pub struct DirectReturnTicketGuard {
    registry: Arc<DirectReturnRegistry>,
    request_id: u128,
    return_ticket: u128,
    rx: Option<oneshot::Receiver<Result<Vec<u8>, RingStreamError>>>,
    completed: bool,
}

impl DirectReturnTicketGuard {
    /// Registered `request_id`.
    #[must_use]
    pub const fn request_id(&self) -> u128 {
        self.request_id
    }

    /// Single-use 128-bit capability secret to embed in [`super::DirectReturnTarget`].
    #[must_use]
    pub const fn return_ticket(&self) -> u128 {
        self.return_ticket
    }

    /// Awaits delivery of the authenticated tail result or mid-ring worker error frame.
    ///
    /// # Errors
    /// Propagates any [`RingStreamError`] delivered by the ring or channel closure.
    pub async fn recv(&mut self) -> Result<Vec<u8>, RingStreamError> {
        let Some(rx) = self.rx.as_mut() else {
            return Err(RingStreamError::Transport {
                url: LAYER_RANGE_RETURN_PATH.to_owned(),
                reason: "DirectReturnTicketGuard awaited more than once".to_owned(),
            });
        };
        let res = rx.await;
        self.rx = None;
        self.completed = true;
        match res {
            Ok(inner) => inner,
            Err(err) => Err(RingStreamError::Transport {
                url: LAYER_RANGE_RETURN_PATH.to_owned(),
                reason: format!("direct-return oneshot sender dropped: {err}"),
            }),
        }
    }

    /// Non-blocking check for an already-delivered tail frame.
    pub(super) fn try_recv(&mut self) -> Option<Result<Vec<u8>, RingStreamError>> {
        let rx = self.rx.as_mut()?;
        match rx.try_recv() {
            Ok(inner) => {
                self.rx = None;
                self.completed = true;
                Some(inner)
            }
            Err(oneshot::error::TryRecvError::Empty | oneshot::error::TryRecvError::Closed) => None,
        }
    }
}

impl Drop for DirectReturnTicketGuard {
    fn drop(&mut self) {
        if !self.completed {
            self.registry.remove_pending(self.request_id);
        }
    }
}

/// Resolved direct-return destination attached to a head pipeline, device, or `AppState`.
#[derive(Debug, Clone)]
pub struct DirectReturnEndpoint {
    return_ws_url: String,
    http_peer_url: String,
    bearer_token: Option<String>,
    registry: Arc<DirectReturnRegistry>,
}

impl DirectReturnEndpoint {
    /// Constructs a [`DirectReturnEndpoint`] targeting an existing server's
    /// `GET /v1/flm/layer-range/return` endpoint (such as `Phone 0`'s `AppState`).
    ///
    /// # Errors
    /// Returns [`RingStreamError::InvalidUrl`] if `return_ws_url` fails URL/path validation.
    pub fn new(
        return_ws_url: String,
        bearer_token: Option<String>,
        registry: Arc<DirectReturnRegistry>,
    ) -> Result<Self, RingStreamError> {
        let parsed = parse_ws_endpoint(&return_ws_url)?;
        if parsed.path != LAYER_RANGE_RETURN_PATH {
            return Err(RingStreamError::InvalidUrl {
                url: return_ws_url,
                reason: format!("return path must equal {LAYER_RANGE_RETURN_PATH}"),
            });
        }
        Ok(Self {
            return_ws_url,
            http_peer_url: parsed.http_origin_url,
            bearer_token,
            registry,
        })
    }

    /// Advertised WebSocket return URL (`ws(s)://<host>:<port>/v1/flm/layer-range/return`).
    #[must_use]
    pub fn return_ws_url(&self) -> &str {
        &self.return_ws_url
    }

    /// Equivalent `http(s)://<host>:<port>` base URL for worker `[[placement.peers]]` allowlists.
    #[must_use]
    pub fn http_peer_url(&self) -> &str {
        &self.http_peer_url
    }

    /// Optional Bearer credential required by the return endpoint.
    #[must_use]
    pub fn bearer_token(&self) -> Option<&str> {
        self.bearer_token.as_deref()
    }

    /// Underlying [`DirectReturnRegistry`].
    #[must_use]
    pub const fn registry(&self) -> &Arc<DirectReturnRegistry> {
        &self.registry
    }

    /// Registers `request_id` and returns both the wire [`super::DirectReturnTarget`] and its
    /// RAII [`DirectReturnTicketGuard`].
    ///
    /// # Errors
    /// Propagates capacity or CSPRNG failures from [`DirectReturnRegistry::register`].
    pub fn issue_target(
        &self,
        request_id: u128,
    ) -> Result<(super::DirectReturnTarget, DirectReturnTicketGuard), RingStreamError> {
        let guard = self.registry.register(request_id)?;
        let target = super::DirectReturnTarget {
            return_ws_url: self.return_ws_url.clone(),
            bearer_token: self.bearer_token.clone(),
            return_ticket: guard.return_ticket(),
        };
        Ok((target, guard))
    }
}

/// Lightweight authenticated local binary WebSocket listener receiving 1-hop tail return frames.
#[derive(Debug)]
pub struct LocalDirectReturnListener {
    local_addr: SocketAddr,
    endpoint: DirectReturnEndpoint,
    shutdown_tx: watch::Sender<bool>,
}

impl LocalDirectReturnListener {
    /// Binds an authenticated loopback (`127.0.0.1:0`) binary WebSocket return listener with a
    /// freshly minted 256-bit random Bearer credential.
    ///
    /// # Errors
    /// Returns [`RingStreamError::Transport`] if the background runtime or TCP bind fails.
    pub fn bind_loopback() -> Result<Self, RingStreamError> {
        let token = generate_hex_bearer_token()?;
        Self::bind_with_options(
            SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 0),
            IpAddr::V4(Ipv4Addr::LOCALHOST),
            Some(token),
        )
    }

    /// Binds a local return listener routed toward `first_hop_ws_url`:
    /// - Binds `127.0.0.1:0` (with 256-bit Bearer token) when the first hop is loopback.
    /// - Binds `0.0.0.0:0` paired with the local outbound interface IP learned via
    ///   `UdpSocket::connect(first_hop)` when the first hop is a LAN IP (relying on the per-request
    ///   128-bit single-use `return_ticket` capability so cleartext bearer tokens never cross LAN).
    ///
    /// # Errors
    /// Returns [`RingStreamError`] on invalid URL, interface discovery failure, or socket bind error.
    pub fn bind_for_first_hop(first_hop_ws_url: &str) -> Result<Self, RingStreamError> {
        let parsed = parse_ws_endpoint(first_hop_ws_url)?;
        if parsed.is_loopback() {
            return Self::bind_loopback();
        }
        let target_ip: IpAddr = parsed
            .host
            .parse()
            .map_err(|err| RingStreamError::InvalidUrl {
                url: first_hop_ws_url.to_owned(),
                reason: format!("LAN interface discovery requires numeric peer IP: {err}"),
            })?;
        let remote_sock = SocketAddr::new(target_ip, parsed.port);
        let probe_bind = if remote_sock.is_ipv6() {
            SocketAddr::from(([0_u16; 8], 0))
        } else {
            SocketAddr::new(IpAddr::V4(Ipv4Addr::UNSPECIFIED), 0)
        };
        let udp = UdpSocket::bind(probe_bind).map_err(|err| RingStreamError::Transport {
            url: first_hop_ws_url.to_owned(),
            reason: format!("UDP local-IP probe bind failed: {err}"),
        })?;
        udp.connect(remote_sock)
            .map_err(|err| RingStreamError::Transport {
                url: first_hop_ws_url.to_owned(),
                reason: format!("UDP local-IP route lookup to {remote_sock} failed: {err}"),
            })?;
        let local_ip = udp
            .local_addr()
            .map_err(|err| RingStreamError::Transport {
                url: first_hop_ws_url.to_owned(),
                reason: format!("UDP local_addr read failed: {err}"),
            })?
            .ip();
        let bind_addr = if local_ip.is_ipv6() {
            SocketAddr::from(([0_u16; 8], 0))
        } else {
            SocketAddr::new(IpAddr::V4(Ipv4Addr::UNSPECIFIED), 0)
        };
        let bearer = if local_ip.is_loopback() {
            Some(generate_hex_bearer_token()?)
        } else {
            None
        };
        Self::bind_with_options(bind_addr, local_ip, bearer)
    }

    /// Binds `bind_addr`, advertises `advertised_ip` in `return_ws_url`, and enforces
    /// `expected_bearer` on every inbound WebSocket upgrade.
    ///
    /// # Errors
    /// Returns [`RingStreamError::Transport`] if binding or runtime startup fails.
    pub fn bind_with_options(
        bind_addr: SocketAddr,
        advertised_ip: IpAddr,
        expected_bearer: Option<String>,
    ) -> Result<Self, RingStreamError> {
        let rt_handle = ring_ws_runtime_handle()?;
        let std_listener =
            std::net::TcpListener::bind(bind_addr).map_err(|err| RingStreamError::Transport {
                url: bind_addr.to_string(),
                reason: format!("failed binding direct-return listener: {err}"),
            })?;
        std_listener
            .set_nonblocking(true)
            .map_err(|err| RingStreamError::Transport {
                url: bind_addr.to_string(),
                reason: format!("failed setting direct-return listener nonblocking: {err}"),
            })?;
        let local_addr = std_listener
            .local_addr()
            .map_err(|err| RingStreamError::Transport {
                url: bind_addr.to_string(),
                reason: format!("failed reading direct-return listener addr: {err}"),
            })?;
        let host_fmt = match advertised_ip {
            IpAddr::V4(v4) => v4.to_string(),
            IpAddr::V6(v6) => format!("[{v6}]"),
        };
        let return_ws_url = format!(
            "ws://{host_fmt}:{}{LAYER_RANGE_RETURN_PATH}",
            local_addr.port()
        );
        let registry = Arc::new(DirectReturnRegistry::default());
        let endpoint = DirectReturnEndpoint::new(
            return_ws_url,
            expected_bearer.clone(),
            Arc::clone(&registry),
        )?;
        let (shutdown_tx, shutdown_rx) = watch::channel(false);
        rt_handle.spawn(run_return_accept_loop(
            std_listener,
            registry,
            expected_bearer,
            shutdown_rx,
        ));
        Ok(Self {
            local_addr,
            endpoint,
            shutdown_tx,
        })
    }

    /// Bound local socket address.
    #[must_use]
    pub const fn local_addr(&self) -> SocketAddr {
        self.local_addr
    }

    /// Shareable [`DirectReturnEndpoint`] pointing at this listener.
    #[must_use]
    pub const fn endpoint(&self) -> &DirectReturnEndpoint {
        &self.endpoint
    }

    /// Advertised `ws://<ip>:<port>/v1/flm/layer-range/return` URL.
    #[must_use]
    pub fn return_ws_url(&self) -> &str {
        self.endpoint.return_ws_url()
    }

    /// Equivalent `http://<ip>:<port>` peer allowlist base URL for worker `[[placement.peers]]`.
    #[must_use]
    pub fn http_peer_url(&self) -> &str {
        self.endpoint.http_peer_url()
    }

    /// Underlying [`DirectReturnRegistry`].
    #[must_use]
    pub const fn registry(&self) -> &Arc<DirectReturnRegistry> {
        self.endpoint.registry()
    }
}

impl Drop for LocalDirectReturnListener {
    fn drop(&mut self) {
        if let Err(err) = self.shutdown_tx.send(true) {
            tracing::trace!(error = %err, "LocalDirectReturnListener accept loop already stopped");
        }
    }
}

fn generate_hex_bearer_token() -> Result<String, RingStreamError> {
    let rng = SystemRandom::new();
    let mut raw = [0_u8; LISTENER_TOKEN_BYTES];
    rng.fill(&mut raw)
        .map_err(|_err| RingStreamError::Transport {
            url: "csprng".to_owned(),
            reason: "SystemRandom failed generating listener bearer token".to_owned(),
        })?;
    let mut out = String::with_capacity(LISTENER_TOKEN_BYTES * 2);
    for byte in raw {
        let hi = usize::from(byte >> 4);
        let lo = usize::from(byte & 0x0f);
        if let Some(&ch) = HEX_DIGITS.get(hi) {
            out.push(char::from(ch));
        }
        if let Some(&ch) = HEX_DIGITS.get(lo) {
            out.push(char::from(ch));
        }
    }
    Ok(out)
}

fn http_status_error(status: u16, msg: &str) -> ErrorResponse {
    let code = http::StatusCode::from_u16(status).unwrap_or(http::StatusCode::FORBIDDEN);
    match http::Response::builder()
        .status(code)
        .body(Some(msg.to_owned()))
    {
        Ok(resp) => resp,
        Err(err) => {
            tracing::warn!(error = %err, "Failed constructing WS handshake rejection");
            http::Response::new(Some(msg.to_owned()))
        }
    }
}

struct ReturnUpgradeAuth {
    expected_bearer: Option<String>,
}

fn check_return_upgrade(
    req: &Request,
    expected_bearer: Option<&str>,
) -> Result<(), (u16, &'static str)> {
    if req.uri().path() != LAYER_RANGE_RETURN_PATH {
        return Err((STATUS_NOT_FOUND, "unknown return path"));
    }
    if let Some(expected) = expected_bearer {
        let Some(raw_hdr) = req.headers().get(AUTHORIZATION) else {
            return Err((STATUS_UNAUTHORIZED, "missing Authorization bearer token"));
        };
        let Ok(raw_str) = raw_hdr.to_str() else {
            return Err((STATUS_UNAUTHORIZED, "invalid Authorization header encoding"));
        };
        let trimmed = raw_str.trim();
        let has_prefix = trimmed
            .get(..BEARER_PREFIX_LEN)
            .is_some_and(|p| p.eq_ignore_ascii_case("Bearer "));
        let presented = if has_prefix {
            trimmed.get(BEARER_PREFIX_LEN..).map_or("", str::trim)
        } else {
            return Err((STATUS_UNAUTHORIZED, "expected Bearer authentication scheme"));
        };
        if !constant_time_eq_bytes(presented.as_bytes(), expected.as_bytes()) {
            return Err((STATUS_UNAUTHORIZED, "invalid return bearer token"));
        }
    }
    Ok(())
}

impl Callback for ReturnUpgradeAuth {
    fn on_request(self, request: &Request, response: Response) -> Result<Response, ErrorResponse> {
        match check_return_upgrade(request, self.expected_bearer.as_deref()) {
            Ok(()) => Ok(response),
            Err((status, msg)) => Err(http_status_error(status, msg)),
        }
    }
}

async fn run_return_accept_loop(
    std_listener: std::net::TcpListener,
    registry: Arc<DirectReturnRegistry>,
    expected_bearer: Option<String>,
    mut shutdown_rx: watch::Receiver<bool>,
) {
    let listener = match TcpListener::from_std(std_listener) {
        Ok(l) => l,
        Err(err) => {
            tracing::warn!(error = %err, "Failed converting direct-return TcpListener to tokio");
            return;
        }
    };
    loop {
        tokio::select! {
            changed = shutdown_rx.changed() => {
                match changed {
                    Ok(()) if !*shutdown_rx.borrow() => {}
                    Ok(()) => break,
                    Err(_closed) => break,
                }
            }
            accepted = listener.accept() => {
                match accepted {
                    Ok((stream, peer_addr)) => {
                        if let Err(err) = stream.set_nodelay(true) {
                            tracing::debug!(peer = %peer_addr, error = %err, "set_nodelay failed on return socket");
                        }
                        let reg = Arc::clone(&registry);
                        let tok = expected_bearer.clone();
                        let stop = shutdown_rx.clone();
                        tokio::spawn(serve_return_connection(stream, reg, tok, stop));
                    }
                    Err(err) => {
                        tracing::debug!(error = %err, "LocalDirectReturnListener accept error");
                    }
                }
            }
        }
    }
}

async fn serve_return_connection(
    stream: TcpStream,
    registry: Arc<DirectReturnRegistry>,
    expected_bearer: Option<String>,
    mut shutdown_rx: watch::Receiver<bool>,
) {
    let ws_cfg = WebSocketConfig::default()
        .max_message_size(Some(MAX_RING_WS_MESSAGE_BYTES))
        .max_frame_size(Some(MAX_RING_WS_MESSAGE_BYTES));
    let callback = ReturnUpgradeAuth { expected_bearer };
    let mut ws =
        match tokio_tungstenite::accept_hdr_async_with_config(stream, callback, Some(ws_cfg)).await
        {
            Ok(sock) => sock,
            Err(err) => {
                tracing::debug!(error = %err, "Rejected inbound direct-return WebSocket upgrade");
                return;
            }
        };

    loop {
        tokio::select! {
            changed = shutdown_rx.changed() => {
                match changed {
                    Ok(()) if !*shutdown_rx.borrow() => {}
                    Ok(()) => break,
                    Err(_closed) => break,
                }
            }
            msg = ws.next() => {
                let Some(item) = msg else { break };
                match item {
                    Ok(Message::Binary(bytes)) => {
                        if is_keepalive_frame(&bytes)
                            || matches!(super::peek_frame_kind(&bytes), Ok(RingFrameKind::GpuWake))
                        {
                            continue;
                        }
                        let raw = bytes.to_vec();
                        if let Err(err) = registry.deliver_frame(raw) {
                            let (req_id, status) = match &err {
                                RingStreamError::TicketMismatch { request_id } => (*request_id, STATUS_FORBIDDEN),
                                _ => (0, STATUS_BAD_REQUEST),
                            };
                            tracing::warn!(error = %err, "DirectReturnRegistry rejected inbound frame");
                            let err_bytes = RingBinaryErrorFrame {
                                request_id: req_id,
                                return_ticket: 0,
                                status_code: status,
                                message: err.to_string(),
                            }
                            .encode();
                            if let Err(send_err) = ws.send(Message::Binary(err_bytes.into())).await {
                                tracing::debug!(error = %send_err, "Failed sending return rejection frame");
                                break;
                            }
                        }
                    }
                    Ok(Message::Ping(payload)) => {
                        if let Err(err) = ws.send(Message::Pong(payload)).await {
                            tracing::debug!(error = %err, "Failed sending return Pong");
                            break;
                        }
                    }
                    Ok(Message::Pong(_)) => {}
                    Ok(Message::Close(_)) => break,
                    Ok(Message::Text(_) | Message::Frame(_)) => {
                        tracing::debug!("Ignoring non-binary frame on direct-return listener");
                    }
                    Err(err) => {
                        tracing::debug!(error = %err, "Direct-return WebSocket connection closed");
                        break;
                    }
                }
            }
        }
    }
}
