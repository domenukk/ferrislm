//! Deterministic TCP/HTTP fault-injection proxy (`ChaosTcpProxy`) and 4-Quadrant Ecosystem Chaos Harness (`L104.G.1`).
//!
//! Supports:
//! - [`ChaosFaultRule::DropAfterBytes`]: Truncates downstream TCP stream after `max_bytes` bytes (simulating mid-SSE TCP RST or interrupted HF Hub shard download).
//! - [`ChaosFaultRule::StallAfterBytes`]: Pauses downstream forwarding after `after_bytes` bytes for `stall_duration` (simulating slow-consumer backpressure).
//! - [`ChaosFaultRule::FragmentChunks`] / [`ChaosFaultRule::FragmentChunksWithDelay`]: Splits downstream writes into `fragment_size`-byte chunks with `TCP_NODELAY` (testing SSE / JSON-RPC frame reassembly).
//! - [`ChaosFaultRule::InjectHttpStatusOnce`] / [`ChaosFaultRule::InjectHttpStatusHeadersOnce`]: Replies immediately to the next connection with an HTTP status (e.g., `429 Too Many Requests` + `Retry-After` + custom headers) before forwarding subsequent retries.
//! - [`ChaosFaultRule::BandwidthCapBytesPerSec`]: Paces downstream byte delivery at `bytes_per_sec`.

use std::{
    collections::VecDeque,
    io::{Read, Write},
    net::{Shutdown, SocketAddr, TcpListener, TcpStream},
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
    thread::{self, JoinHandle},
    time::{Duration, Instant},
};

/// Fault-injection rule applied by [`ChaosTcpProxy`] (`L104.G.1`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ChaosFaultRule {
    /// Forward at most `max_bytes` downstream bytes on the connection, then immediately close/reset the socket.
    DropAfterBytes {
        /// Maximum downstream bytes to deliver before closing the socket.
        max_bytes: usize,
    },
    /// Pause downstream delivery for `stall_duration` once `after_bytes` bytes have been forwarded.
    StallAfterBytes {
        /// Byte threshold at which the stall begins.
        after_bytes: usize,
        /// Duration of the injected stall.
        stall_duration: Duration,
    },
    /// Split all downstream writes into small `fragment_size`-byte TCP segments.
    FragmentChunks {
        /// Maximum bytes per `write_all` syscall (`>= 1`).
        fragment_size: usize,
    },
    /// Split all downstream writes into `fragment_size`-byte TCP segments with `inter_chunk_delay`.
    FragmentChunksWithDelay {
        /// Maximum bytes per `write_all` syscall (`>= 1`).
        fragment_size: usize,
        /// Delay inserted between fragmented writes.
        inter_chunk_delay: Duration,
    },
    /// Intercept the connection and immediately return a synthetic HTTP status response (e.g. `429 Too Many Requests`).
    InjectHttpStatusOnce {
        /// HTTP status code (e.g. `429`, `502`, `503`).
        status_code: u16,
        /// Optional `Retry-After` header value in seconds.
        retry_after_secs: Option<u32>,
        /// Response body payload.
        body: String,
    },
    /// Intercept the connection and immediately return a synthetic HTTP status response with custom headers.
    InjectHttpStatusHeadersOnce {
        /// HTTP status code (e.g. `429`, `502`, `503`).
        status_code: u16,
        /// Optional `Retry-After` header value in seconds.
        retry_after_secs: Option<u32>,
        /// Extra response headers (`(name, value)`).
        headers: Vec<(String, String)>,
        /// Response body payload.
        body: String,
    },
    /// Cap downstream transfer rate to `bytes_per_sec` bytes per second.
    BandwidthCapBytesPerSec {
        /// Target rate limit in bytes per second.
        bytes_per_sec: usize,
    },
}

/// Snapshot of [`ChaosTcpProxy`] telemetry counters (`L104.G.1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct ChaosProxyTelemetry {
    /// Total client TCP connections accepted by the proxy.
    pub accepted_connections: u64,
    /// Total request bytes forwarded from client to upstream server.
    pub bytes_forwarded_upstream: u64,
    /// Total response bytes forwarded from upstream server to client.
    pub bytes_forwarded_downstream: u64,
    /// Total fault rules triggered across connections.
    pub faults_injected: u64,
    /// Total one-shot HTTP status responses injected (e.g. HTTP 429).
    pub http_status_injections: u64,
    /// Total connections truncated early via `DropAfterBytes`.
    pub truncated_connections: u64,
}

#[derive(Debug, Default)]
struct ChaosMetricsAtoms {
    accepted_connections: AtomicU64,
    bytes_forwarded_upstream: AtomicU64,
    bytes_forwarded_downstream: AtomicU64,
    faults_injected: AtomicU64,
    http_status_injections: AtomicU64,
    truncated_connections: AtomicU64,
}

impl ChaosMetricsAtoms {
    fn snapshot(&self) -> ChaosProxyTelemetry {
        ChaosProxyTelemetry {
            accepted_connections: self.accepted_connections.load(Ordering::Acquire),
            bytes_forwarded_upstream: self.bytes_forwarded_upstream.load(Ordering::Acquire),
            bytes_forwarded_downstream: self.bytes_forwarded_downstream.load(Ordering::Acquire),
            faults_injected: self.faults_injected.load(Ordering::Acquire),
            http_status_injections: self.http_status_injections.load(Ordering::Acquire),
            truncated_connections: self.truncated_connections.load(Ordering::Acquire),
        }
    }
}

/// Programmable TCP/HTTP fault-injection proxy between clients and an upstream TCP server (`L104.G.1`).
#[derive(Debug)]
pub struct ChaosTcpProxy {
    listen_addr: SocketAddr,
    upstream_addr: SocketAddr,
    stop_flag: Arc<AtomicBool>,
    one_shot_rules: Arc<Mutex<VecDeque<Vec<ChaosFaultRule>>>>,
    persistent_rules: Arc<Mutex<Vec<ChaosFaultRule>>>,
    metrics: Arc<ChaosMetricsAtoms>,
    acceptor_thread: Option<JoinHandle<()>>,
}

impl ChaosTcpProxy {
    /// Spawn a new `ChaosTcpProxy` bound to `127.0.0.1:0` forwarding to `upstream_addr`.
    ///
    /// # Errors
    /// Returns [`std::io::Error`] if binding the local TCP listener fails.
    pub fn start(upstream_addr: SocketAddr) -> std::io::Result<Self> {
        let listener = TcpListener::bind("127.0.0.1:0")?;
        listener.set_nonblocking(true)?;
        let listen_addr = listener.local_addr()?;

        let stop_flag = Arc::new(AtomicBool::new(false));
        let one_shot_rules = Arc::new(Mutex::new(VecDeque::new()));
        let persistent_rules = Arc::new(Mutex::new(Vec::new()));
        let metrics = Arc::new(ChaosMetricsAtoms::default());

        let stop_clone = Arc::clone(&stop_flag);
        let one_shot_clone = Arc::clone(&one_shot_rules);
        let persistent_clone = Arc::clone(&persistent_rules);
        let metrics_clone = Arc::clone(&metrics);

        let acceptor_thread = thread::Builder::new()
            .name("chaos-tcp-proxy".to_owned())
            .spawn(move || {
                run_acceptor_loop(
                    &listener,
                    upstream_addr,
                    &stop_clone,
                    &one_shot_clone,
                    &persistent_clone,
                    &metrics_clone,
                );
            })?;

        Ok(Self {
            listen_addr,
            upstream_addr,
            stop_flag,
            one_shot_rules,
            persistent_rules,
            metrics,
            acceptor_thread: Some(acceptor_thread),
        })
    }

    /// Socket address (`127.0.0.1:<port>`) where `ChaosTcpProxy` is listening.
    #[must_use]
    pub const fn listen_addr(&self) -> SocketAddr {
        self.listen_addr
    }

    /// Upstream server socket address.
    #[must_use]
    pub const fn upstream_addr(&self) -> SocketAddr {
        self.upstream_addr
    }

    /// Base HTTP URL (`http://127.0.0.1:<port>`) for HTTP/SSE clients connecting through the proxy.
    #[must_use]
    pub fn endpoint_url(&self) -> String {
        format!("http://{}", self.listen_addr)
    }

    /// Enqueue a single fault rule that will be consumed by the next incoming connection (`FIFO`).
    pub fn push_rule_once(&self, rule: ChaosFaultRule) {
        self.push_rules_once([rule]);
    }

    /// Enqueue a batch of fault rules that will all apply together to the next incoming connection (`FIFO`).
    pub fn push_rules_once<I>(&self, rules: I)
    where
        I: IntoIterator<Item = ChaosFaultRule>,
    {
        let batch: Vec<ChaosFaultRule> = rules.into_iter().collect();
        if batch.is_empty() {
            return;
        }
        match self.one_shot_rules.lock() {
            Ok(mut q) => q.push_back(batch),
            Err(err) => tracing::warn!(%err, "Failed to lock one_shot_rules in push_rules_once"),
        }
    }

    /// Enqueue a batch of fault rules for the next incoming connection (alias for [`Self::push_rules_once`]).
    pub fn push_rule_bundle_once<I>(&self, rules: I)
    where
        I: IntoIterator<Item = ChaosFaultRule>,
    {
        self.push_rules_once(rules);
    }

    /// Set persistent fault rules applied to every subsequent connection.
    pub fn set_persistent_rules(&self, rules: Vec<ChaosFaultRule>) {
        match self.persistent_rules.lock() {
            Ok(mut guard) => *guard = rules,
            Err(err) => {
                tracing::warn!(%err, "Failed to lock persistent_rules in set_persistent_rules");
            }
        }
    }

    /// Clear both one-shot and persistent fault rules.
    pub fn clear_rules(&self) {
        match self.one_shot_rules.lock() {
            Ok(mut q) => q.clear(),
            Err(err) => tracing::warn!(%err, "Failed to lock one_shot_rules in clear_rules"),
        }
        match self.persistent_rules.lock() {
            Ok(mut p) => p.clear(),
            Err(err) => tracing::warn!(%err, "Failed to lock persistent_rules in clear_rules"),
        }
    }

    /// Snapshot current telemetry counters.
    #[must_use]
    pub fn telemetry(&self) -> ChaosProxyTelemetry {
        self.metrics.snapshot()
    }
}

impl Drop for ChaosTcpProxy {
    fn drop(&mut self) {
        self.stop_flag.store(true, Ordering::Release);
        match TcpStream::connect_timeout(&self.listen_addr, Duration::from_millis(25)) {
            Ok(stream) => {
                if let Err(err) = stream.shutdown(Shutdown::Both) {
                    tracing::debug!(%err, "Wakeup socket shutdown in ChaosTcpProxy::drop");
                }
            }
            Err(err) => {
                tracing::debug!(%err, "Wakeup socket connect in ChaosTcpProxy::drop");
            }
        }
        if let Some(handle) = self.acceptor_thread.take()
            && let Err(err) = handle.join()
        {
            tracing::warn!(?err, "ChaosTcpProxy acceptor thread panicked during join");
        }
    }
}

fn run_acceptor_loop(
    listener: &TcpListener,
    upstream_addr: SocketAddr,
    stop_flag: &Arc<AtomicBool>,
    one_shot_rules: &Arc<Mutex<VecDeque<Vec<ChaosFaultRule>>>>,
    persistent_rules: &Arc<Mutex<Vec<ChaosFaultRule>>>,
    metrics: &Arc<ChaosMetricsAtoms>,
) {
    while !stop_flag.load(Ordering::Acquire) {
        match listener.accept() {
            Ok((client_stream, _peer)) => {
                if stop_flag.load(Ordering::Acquire) {
                    break;
                }
                metrics.accepted_connections.fetch_add(1, Ordering::AcqRel);
                let mut active_rules = Vec::new();
                match one_shot_rules.lock() {
                    Ok(mut q) => {
                        if let Some(batch) = q.pop_front() {
                            active_rules.extend(batch);
                        }
                    }
                    Err(err) => {
                        tracing::warn!(%err, "Failed to lock one_shot_rules in acceptor loop");
                    }
                }
                match persistent_rules.lock() {
                    Ok(p) => {
                        active_rules.extend(p.iter().cloned());
                    }
                    Err(err) => {
                        tracing::warn!(%err, "Failed to lock persistent_rules in acceptor loop");
                    }
                }
                let metrics_conn = Arc::clone(metrics);
                let stop_conn = Arc::clone(stop_flag);
                if let Err(err) = thread::Builder::new()
                    .name("chaos-proxy-conn".to_owned())
                    .spawn(move || {
                        handle_proxy_connection(
                            client_stream,
                            upstream_addr,
                            &active_rules,
                            &metrics_conn,
                            &stop_conn,
                        );
                    })
                {
                    tracing::warn!(%err, "Failed to spawn chaos-proxy-conn worker");
                }
            }
            Err(err) if err.kind() == std::io::ErrorKind::WouldBlock => {
                thread::sleep(Duration::from_millis(2));
            }
            Err(err) => {
                tracing::debug!(%err, "ChaosTcpProxy accept error");
                thread::sleep(Duration::from_millis(5));
            }
        }
    }
}

fn read_full_http_request(client: &mut TcpStream) -> Vec<u8> {
    let mut buf = Vec::with_capacity(4096);
    let mut chunk = [0u8; 4096];
    let mut header_end: Option<usize> = None;
    let mut expected_total: Option<usize> = None;

    loop {
        match client.read(&mut chunk) {
            Ok(0) => break,
            Ok(n) => {
                if let Some(slice) = chunk.get(..n) {
                    buf.extend_from_slice(slice);
                }
                if header_end.is_none()
                    && let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n")
                {
                    let h_end = pos + 4;
                    header_end = Some(h_end);
                    let headers_str = String::from_utf8_lossy(buf.get(..h_end).unwrap_or(&[]));
                    let mut content_len = 0usize;
                    for line in headers_str.lines() {
                        if let Some((k, v)) = line.split_once(':')
                            && k.trim().eq_ignore_ascii_case("content-length")
                            && let Ok(parsed) = v.trim().parse::<usize>()
                        {
                            content_len = parsed;
                        }
                    }
                    expected_total = Some(h_end.saturating_add(content_len));
                }
                if let Some(total) = expected_total
                    && buf.len() >= total
                {
                    break;
                }
            }
            Err(err) => {
                tracing::debug!(error = %err, "stop reading headers on error");
                break;
            }
        }
    }

    if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
        let headers_slice = buf.get(..pos).unwrap_or(&[]);
        let body_slice = buf.get((pos + 4)..).unwrap_or(&[]);
        let headers_str = String::from_utf8_lossy(headers_slice);
        let mut rebuilt = String::with_capacity(headers_str.len() + 32);
        for (idx, line) in headers_str.split("\r\n").enumerate() {
            if idx > 0 {
                rebuilt.push_str("\r\n");
            }
            if line
                .split_once(':')
                .is_some_and(|(k, _)| k.trim().eq_ignore_ascii_case("connection"))
            {
                rebuilt.push_str("Connection: close");
            } else {
                rebuilt.push_str(line);
            }
        }
        if !rebuilt.to_ascii_lowercase().contains("connection: close") {
            rebuilt.push_str("\r\nConnection: close");
        }
        rebuilt.push_str("\r\n\r\n");
        let mut final_req = rebuilt.into_bytes();
        final_req.extend_from_slice(body_slice);
        return final_req;
    }

    buf
}

fn write_injected_http_status(
    client: &mut TcpStream,
    status_code: u16,
    retry_after_secs: Option<u32>,
    extra_headers: &[(String, String)],
    body: &str,
    metrics: &ChaosMetricsAtoms,
) {
    metrics.faults_injected.fetch_add(1, Ordering::AcqRel);
    metrics
        .http_status_injections
        .fetch_add(1, Ordering::AcqRel);
    let status_text = match status_code {
        404 => "Not Found",
        429 => "Too Many Requests",
        502 => "Bad Gateway",
        503 => "Service Unavailable",
        _ => "Chaos Fault Injected",
    };
    let retry_header =
        retry_after_secs.map_or_else(String::new, |s| format!("Retry-After: {s}\r\n"));
    let mut custom_hdrs = String::new();
    for (k, v) in extra_headers {
        custom_hdrs.push_str(k);
        custom_hdrs.push_str(": ");
        custom_hdrs.push_str(v);
        custom_hdrs.push_str("\r\n");
    }
    let response = format!(
        "HTTP/1.1 {status_code} {status_text}\r\n{retry_header}{custom_hdrs}Content-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    if let Err(err) = client.write_all(response.as_bytes()) {
        tracing::debug!(%err, "Failed writing injected HTTP status response");
    }
    if let Err(err) = client.flush() {
        tracing::debug!(%err, "Failed flushing injected HTTP status response");
    }
    if let Err(err) = client.shutdown(Shutdown::Write) {
        tracing::debug!(%err, "Failed shutting down write half of client connection");
    }
    let mut drain_buf = [0u8; 1024];
    loop {
        match client.read(&mut drain_buf) {
            Ok(0) => break,
            Ok(_) => {}
            Err(err) => {
                tracing::debug!(%err, "Finished draining client connection");
                break;
            }
        }
    }
}

fn try_inject_http_status_rule(
    client: &mut TcpStream,
    rules: &[ChaosFaultRule],
    metrics: &ChaosMetricsAtoms,
) -> bool {
    for rule in rules {
        match rule {
            ChaosFaultRule::InjectHttpStatusOnce {
                status_code,
                retry_after_secs,
                body,
            } => {
                write_injected_http_status(
                    client,
                    *status_code,
                    *retry_after_secs,
                    &[],
                    body,
                    metrics,
                );
                return true;
            }
            ChaosFaultRule::InjectHttpStatusHeadersOnce {
                status_code,
                retry_after_secs,
                headers,
                body,
            } => {
                write_injected_http_status(
                    client,
                    *status_code,
                    *retry_after_secs,
                    headers,
                    body,
                    metrics,
                );
                return true;
            }
            _ => {}
        }
    }
    false
}

struct DownstreamFaultConfig {
    drop_limit: Option<usize>,
    stall_rule: Option<(usize, Duration)>,
    fragment_size: usize,
    fragment_delay: Duration,
    bw_cap: Option<usize>,
}

impl DownstreamFaultConfig {
    fn from_rules(rules: &[ChaosFaultRule]) -> Self {
        let drop_limit = rules.iter().find_map(|r| match r {
            ChaosFaultRule::DropAfterBytes { max_bytes } => Some(*max_bytes),
            _ => None,
        });
        let stall_rule = rules.iter().find_map(|r| match r {
            ChaosFaultRule::StallAfterBytes {
                after_bytes,
                stall_duration,
            } => Some((*after_bytes, *stall_duration)),
            _ => None,
        });
        let (fragment_size, fragment_delay) = rules
            .iter()
            .find_map(|r| match r {
                ChaosFaultRule::FragmentChunks { fragment_size } => {
                    Some(((*fragment_size).max(1), Duration::ZERO))
                }
                ChaosFaultRule::FragmentChunksWithDelay {
                    fragment_size,
                    inter_chunk_delay,
                } => Some(((*fragment_size).max(1), *inter_chunk_delay)),
                _ => None,
            })
            .unwrap_or((4096, Duration::ZERO));
        let bw_cap = rules.iter().find_map(|r| match r {
            ChaosFaultRule::BandwidthCapBytesPerSec { bytes_per_sec } => {
                Some((*bytes_per_sec).max(1))
            }
            _ => None,
        });
        Self {
            drop_limit,
            stall_rule,
            fragment_size,
            fragment_delay,
            bw_cap,
        }
    }
}

fn forward_downstream_stream(
    client: &mut TcpStream,
    upstream: &mut TcpStream,
    cfg: &DownstreamFaultConfig,
    metrics: &ChaosMetricsAtoms,
    stop_flag: &AtomicBool,
) {
    let mut stalled_already = false;
    let mut downstream_sent = 0usize;
    let start_instant = Instant::now();
    let mut read_chunk = vec![0u8; cfg.fragment_size];

    while !stop_flag.load(Ordering::Acquire) {
        match upstream.read(&mut read_chunk) {
            Ok(0) => break,
            Ok(n) => {
                let allowed = if let Some(limit) = cfg.drop_limit {
                    limit.saturating_sub(downstream_sent).min(n)
                } else {
                    n
                };

                if let Some((stall_at, stall_dur)) = cfg.stall_rule
                    && !stalled_already
                    && downstream_sent.saturating_add(allowed) >= stall_at
                {
                    stalled_already = true;
                    metrics.faults_injected.fetch_add(1, Ordering::AcqRel);
                    thread::sleep(stall_dur);
                }

                if allowed > 0
                    && let Some(slice) = read_chunk.get(..allowed)
                {
                    if let Err(err) = client.write_all(slice) {
                        tracing::debug!(%err, "Downstream client disconnected during write");
                        break;
                    }
                    if let Err(err) = client.flush() {
                        tracing::debug!(%err, "Downstream client flush error");
                        break;
                    }
                    if !cfg.fragment_delay.is_zero() {
                        thread::sleep(cfg.fragment_delay);
                    }
                    downstream_sent = downstream_sent.saturating_add(allowed);
                    metrics
                        .bytes_forwarded_downstream
                        .fetch_add(allowed as u64, Ordering::AcqRel);
                }

                if let Some(rate) = cfg.bw_cap {
                    let expected_ms = (downstream_sent as u64)
                        .saturating_mul(1000)
                        .div_euclid((rate as u64).max(1));
                    let elapsed_ms = match u64::try_from(start_instant.elapsed().as_millis()) {
                        Ok(ms) => ms,
                        Err(err) => {
                            tracing::debug!(%err, "Elapsed millis exceeded u64");
                            expected_ms
                        }
                    };
                    if expected_ms > elapsed_ms {
                        thread::sleep(Duration::from_millis(expected_ms - elapsed_ms));
                    }
                }

                if let Some(limit) = cfg.drop_limit
                    && downstream_sent >= limit
                {
                    metrics.faults_injected.fetch_add(1, Ordering::AcqRel);
                    metrics.truncated_connections.fetch_add(1, Ordering::AcqRel);
                    break;
                }
            }
            Err(err)
                if err.kind() == std::io::ErrorKind::WouldBlock
                    || err.kind() == std::io::ErrorKind::TimedOut =>
            {
                break;
            }
            Err(err) => {
                tracing::debug!(%err, "Upstream read error in ChaosTcpProxy");
                break;
            }
        }
    }
}

fn handle_proxy_connection(
    mut client: TcpStream,
    upstream_addr: SocketAddr,
    rules: &[ChaosFaultRule],
    metrics: &ChaosMetricsAtoms,
    stop_flag: &AtomicBool,
) {
    if let Err(err) = client.set_nodelay(true) {
        tracing::debug!(%err, "Failed to set TCP_NODELAY on client stream");
    }
    if let Err(err) = client.set_read_timeout(Some(Duration::from_millis(250))) {
        tracing::debug!(%err, "Failed to set read timeout on client stream");
    }

    let req_buf = read_full_http_request(&mut client);
    if req_buf.is_empty() {
        return;
    }

    if try_inject_http_status_rule(&mut client, rules, metrics) {
        return;
    }

    let mut upstream = match TcpStream::connect_timeout(&upstream_addr, Duration::from_secs(2)) {
        Ok(s) => s,
        Err(err) => {
            tracing::debug!(%err, "Failed connecting to upstream server");
            return;
        }
    };
    if let Err(err) = upstream.set_read_timeout(Some(Duration::from_secs(3))) {
        tracing::debug!(%err, "Failed setting upstream read timeout");
    }
    if let Err(err) = upstream.write_all(&req_buf) {
        tracing::debug!(%err, "Failed forwarding request to upstream");
        return;
    }
    metrics
        .bytes_forwarded_upstream
        .fetch_add(req_buf.len() as u64, Ordering::AcqRel);

    let cfg = DownstreamFaultConfig::from_rules(rules);
    forward_downstream_stream(&mut client, &mut upstream, &cfg, metrics, stop_flag);

    if let Err(err) = client.shutdown(Shutdown::Both) {
        tracing::debug!(%err, "Client shutdown in ChaosTcpProxy");
    }
    if let Err(err) = upstream.shutdown(Shutdown::Both) {
        tracing::debug!(%err, "Upstream shutdown in ChaosTcpProxy");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_chaos_proxy_drop_after_bytes_and_status_injection() -> std::io::Result<()> {
        let upstream_listener = TcpListener::bind("127.0.0.1:0")?;
        let upstream_addr = upstream_listener.local_addr()?;

        thread::spawn(move || {
            for stream in upstream_listener.incoming().flatten() {
                let mut conn = stream;
                let mut buf = [0u8; 1024];
                match conn.read(&mut buf) {
                    Ok(n) => {
                        tracing::trace!(bytes_read = n, "Upstream read request");
                    }
                    Err(err) => {
                        tracing::debug!(%err, "Upstream read error");
                    }
                }
                let body = "0123456789abcdef0123456789abcdef";
                let resp = format!(
                    "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                    body.len()
                );
                if let Err(err) = conn.write_all(resp.as_bytes()) {
                    tracing::debug!(%err, "Upstream write error");
                }
            }
        });

        let proxy = ChaosTcpProxy::start(upstream_addr)?;
        proxy.push_rule_once(ChaosFaultRule::InjectHttpStatusOnce {
            status_code: 429,
            retry_after_secs: Some(2),
            body: "{\"error\":\"rate_limited\"}".to_owned(),
        });

        {
            let mut s1 = TcpStream::connect(proxy.listen_addr())?;
            s1.write_all(b"GET /test HTTP/1.1\r\nHost: localhost\r\n\r\n")?;
            let mut resp1 = String::new();
            match s1.read_to_string(&mut resp1) {
                Ok(n) => {
                    tracing::trace!(bytes = n, "Read status injection response");
                }
                Err(err) => {
                    tracing::debug!(%err, "Read status injection error");
                }
            }
            assert!(resp1.contains("429 Too Many Requests"));
            assert!(resp1.contains("Retry-After: 2"));
        }

        proxy.push_rule_once(ChaosFaultRule::DropAfterBytes { max_bytes: 24 });
        {
            let mut s2 = TcpStream::connect(proxy.listen_addr())?;
            s2.write_all(b"GET /test HTTP/1.1\r\nHost: localhost\r\n\r\n")?;
            let mut resp2 = Vec::new();
            match s2.read_to_end(&mut resp2) {
                Ok(n) => {
                    tracing::trace!(bytes = n, "Read drop after bytes response");
                }
                Err(err) => {
                    tracing::debug!(%err, "Read drop after bytes error");
                }
            }
            assert_eq!(resp2.len(), 24);
        }

        let snap = proxy.telemetry();
        assert_eq!(snap.http_status_injections, 1);
        assert_eq!(snap.truncated_connections, 1);
        Ok(())
    }

    #[test]
    fn test_chaos_proxy_rule_bundling_once() -> std::io::Result<()> {
        let upstream_listener = TcpListener::bind("127.0.0.1:0")?;
        let upstream_addr = upstream_listener.local_addr()?;

        thread::spawn(move || {
            for stream in upstream_listener.incoming().flatten() {
                let mut conn = stream;
                let mut buf = [0u8; 1024];
                match conn.read(&mut buf) {
                    Ok(n) => {
                        tracing::trace!(bytes_read = n, "Upstream read bundle request");
                    }
                    Err(err) => {
                        tracing::debug!(%err, "Upstream read error");
                    }
                }
                let body = "0123456789abcdef0123456789abcdef";
                let resp = format!(
                    "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                    body.len()
                );
                if let Err(err) = conn.write_all(resp.as_bytes()) {
                    tracing::debug!(%err, "Upstream write error");
                }
            }
        });

        let proxy = ChaosTcpProxy::start(upstream_addr)?;

        // Bundle two rules for connection 1: StallAfterBytes + DropAfterBytes
        proxy.push_rules_once([
            ChaosFaultRule::StallAfterBytes {
                after_bytes: 5,
                stall_duration: Duration::from_millis(5),
            },
            ChaosFaultRule::DropAfterBytes { max_bytes: 20 },
        ]);

        {
            let mut s1 = TcpStream::connect(proxy.listen_addr())?;
            s1.write_all(b"GET /bundle HTTP/1.1\r\nHost: localhost\r\n\r\n")?;
            let mut resp1 = Vec::new();
            match s1.read_to_end(&mut resp1) {
                Ok(n) => {
                    tracing::trace!(bytes = n, "Read bundled response");
                }
                Err(err) => {
                    tracing::debug!(%err, "Read bundled error");
                }
            }
            assert_eq!(resp1.len(), 20);
        }

        // Connection 2 should have no rules left in the queue
        {
            let mut s2 = TcpStream::connect(proxy.listen_addr())?;
            s2.write_all(b"GET /bundle HTTP/1.1\r\nHost: localhost\r\n\r\n")?;
            let mut resp2 = Vec::new();
            match s2.read_to_end(&mut resp2) {
                Ok(n) => {
                    tracing::trace!(bytes = n, "Read clean response");
                }
                Err(err) => {
                    tracing::debug!(%err, "Read clean error");
                }
            }
            assert!(resp2.len() > 20);
        }

        let snap = proxy.telemetry();
        assert_eq!(snap.truncated_connections, 1);
        assert!(snap.faults_injected >= 2);
        Ok(())
    }
}
