#![cfg(not(target_arch = "wasm32"))]
#![forbid(unsafe_code)]
//! Domain-allowlisted loopback HTTP and HTTPS `CONNECT` egress proxy for OS-contained subprocesses.
//!
//! Binds strictly to `127.0.0.1:0` and exports proxy environment variables (`HTTP_PROXY`,
//! `HTTPS_PROXY`, `ALL_PROXY`, `http_proxy`, `https_proxy`, `NO_PROXY`). Enforces exact and
//! `*.domain` wildcard allowlisting, destination port limits, and unconditional pre-resolution
//! plus post-DNS SSRF verification with IP-pinned upstream dialing.

use std::{
    fmt,
    net::{IpAddr, Ipv6Addr, SocketAddr},
    str::FromStr,
    sync::{
        Arc, Mutex,
        atomic::{AtomicU64, Ordering},
    },
    time::Duration,
};

use flm_config::{
    is_ssrf_blocked_hostname, is_ssrf_blocked_ip,
    ssrf::{HOST_LOCALHOST, is_ssrf_blocked_ip_with_options, parse_ip_or_numeric_host},
};
use serde::{Deserialize, Serialize};
use tokio::{
    io::{AsyncReadExt, AsyncWriteExt, copy, copy_bidirectional},
    net::{TcpListener, TcpStream, lookup_host},
    sync::watch,
    task::{JoinHandle, JoinSet},
    time::{sleep, timeout},
};

/// Default destination HTTP TCP port (`80`).
pub const DEFAULT_EGRESS_HTTP_PORT: u16 = 80;
/// Default destination HTTPS TCP port (`443`).
pub const DEFAULT_EGRESS_HTTPS_PORT: u16 = 443;
/// Default allowed destination TCP ports (`[80, 443]`).
pub const DEFAULT_EGRESS_ALLOWED_PORTS: [u16; 2] =
    [DEFAULT_EGRESS_HTTP_PORT, DEFAULT_EGRESS_HTTPS_PORT];
/// Uppercase HTTP proxy environment variable name.
pub const ENV_HTTP_PROXY: &str = "HTTP_PROXY";
/// Uppercase HTTPS proxy environment variable name.
pub const ENV_HTTPS_PROXY: &str = "HTTPS_PROXY";
/// Protocol-wide proxy environment variable name.
pub const ENV_ALL_PROXY: &str = "ALL_PROXY";
/// Lowercase HTTP proxy environment variable name.
pub const ENV_HTTP_PROXY_LOWER: &str = "http_proxy";
/// Lowercase HTTPS proxy environment variable name.
pub const ENV_HTTPS_PROXY_LOWER: &str = "https_proxy";
/// Proxy bypass environment variable cleared for contained children.
pub const ENV_NO_PROXY: &str = "NO_PROXY";
/// Empty `NO_PROXY` value preventing inherited host bypass lists.
pub const DEFAULT_NO_PROXY_VALUE: &str = "";
/// Maximum buffered HTTP request header bytes (`32 KiB`).
pub const MAX_PROXY_REQUEST_HEAD_BYTES: usize = 32 * 1024;
/// Timeout for reading the initial client HTTP request head (`10s`).
pub const DEFAULT_HEADER_READ_TIMEOUT: Duration = Duration::from_secs(10);
/// Timeout for establishing the pinned upstream TCP connection (`10s`).
pub const DEFAULT_UPSTREAM_CONNECT_TIMEOUT: Duration = Duration::from_secs(10);

const LOOPBACK_BIND_ADDR: &str = "127.0.0.1:0";
const PROXY_URL_PREFIX: &str = "http://127.0.0.1:";
const READ_CHUNK_BYTES: usize = 4096;
const ORIGIN_HEAD_CAPACITY: usize = 256;
const ACCEPT_ERROR_BACKOFF: Duration = Duration::from_millis(10);
const METHOD_CONNECT: &str = "CONNECT";
const HTTP_VERSIONS: &[&str] = &["HTTP/1.1", "HTTP/1.0"];
const HTTP_SCHEME_PREFIX: &str = "http://";
const ROOT_PATH: &str = "/";
const WILDCARD_PREFIX: &str = "*.";
const HEADER_END_DELIM: &[u8; 4] = b"\r\n\r\n";
const CRLF: &str = "\r\n";
const HEADER_SEP: &str = ": ";
const HEADER_HOST: &str = "host";
const HEADER_HOST_CANONICAL: &str = "Host";
const HEADER_CONTENT_LENGTH: &str = "content-length";
const HEADER_TRANSFER_ENCODING: &str = "transfer-encoding";
const STRIPPED_HOP_HEADERS: &[&str] = &[
    "proxy-connection",
    "proxy-authorization",
    "connection",
    "keep-alive",
];
const CONNECTION_CLOSE_LINE: &str = "Connection: close\r\n";
const CONTENT_TYPE_TEXT_PLAIN: &str = "text/plain; charset=utf-8";
const STATUS_200_ESTABLISHED: &str = "HTTP/1.1 200 Connection Established\r\n\r\n";
const STATUS_400_BAD_REQUEST: &str = "HTTP/1.1 400 Bad Request";
const STATUS_403_FORBIDDEN: &str = "HTTP/1.1 403 Forbidden";
const STATUS_502_BAD_GATEWAY: &str = "HTTP/1.1 502 Bad Gateway";
const STATUS_504_GATEWAY_TIMEOUT: &str = "HTTP/1.1 504 Gateway Timeout";

/// Errors returned while starting a [`SandboxEgressProxyHandle`].
#[derive(Debug, thiserror::Error)]
pub enum SandboxEgressError {
    /// Failed to bind the loopback TCP listener.
    #[error("failed to bind sandbox egress proxy listener on {LOOPBACK_BIND_ADDR}: {0}")]
    Bind(#[source] std::io::Error),
    /// Failed to query the OS-assigned local socket address.
    #[error("failed to read sandbox egress proxy local address: {0}")]
    LocalAddr(#[source] std::io::Error),
}

/// Snapshot of atomic request counters recorded by [`SandboxEgressProxyHandle`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SandboxEgressMetrics {
    /// Requests permitted through SSRF, port, domain, and resolved-IP checks.
    pub allowed_requests: u64,
    /// Total requests denied by domain/port allowlists or SSRF checks.
    pub blocked_requests: u64,
    /// Subset of blocked requests denied specifically by SSRF hostname or IP rules.
    pub ssrf_blocked_requests: u64,
}

#[derive(Debug, Default)]
struct AtomicEgressMetrics {
    allowed: AtomicU64,
    blocked: AtomicU64,
    ssrf_blocked: AtomicU64,
}

/// Domain, port, and SSRF policy enforced by [`SandboxEgressProxyHandle`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SandboxEgressPolicy {
    /// Allowed exact domains (`"crates.io"`) or subdomain wildcards (`"*.github.com"`).
    pub allowed_domains: Vec<String>,
    /// Allowed destination TCP ports (defaults to `[80, 443]`).
    pub allow_ports: Vec<u16>,
    /// Permits loopback (`127.0.0.0/8`, `::1`, `localhost`) strictly in tests (`false` by default).
    #[serde(skip)]
    pub allow_loopback_for_tests: bool,
}

impl Default for SandboxEgressPolicy {
    fn default() -> Self {
        Self::new(Vec::new())
    }
}

impl SandboxEgressPolicy {
    /// Creates a policy permitting `allowed_domains` on ports `[80, 443]` with loopback denied.
    #[must_use]
    pub fn new(allowed_domains: Vec<String>) -> Self {
        Self {
            allowed_domains,
            allow_ports: DEFAULT_EGRESS_ALLOWED_PORTS.to_vec(),
            allow_loopback_for_tests: false,
        }
    }
    /// Overrides the allowed destination TCP ports.
    #[must_use]
    pub fn with_ports(mut self, allow_ports: Vec<u16>) -> Self {
        self.allow_ports = allow_ports;
        self
    }
    /// Enables or disables loopback targets strictly for local unit/integration tests.
    #[must_use]
    pub const fn with_loopback_for_tests(mut self, allow_loopback: bool) -> Self {
        self.allow_loopback_for_tests = allow_loopback;
        self
    }
    /// Returns `true` when `port` is non-zero and present in [`Self::allow_ports`].
    #[must_use]
    pub fn is_port_allowed(&self, port: u16) -> bool {
        port != 0 && self.allow_ports.contains(&port)
    }
    /// Returns `true` when `host` matches an exact or `*.domain` entry in [`Self::allowed_domains`].
    #[must_use]
    pub fn is_domain_allowed(&self, host: &str) -> bool {
        normalize_host(host).is_some_and(|h| {
            self.allowed_domains
                .iter()
                .any(|p| domain_matches_pattern(&h, p))
        })
    }
    /// Returns `true` when `host` violates pre-resolution SSRF hostname or IP rules.
    #[must_use]
    pub fn is_host_ssrf_blocked(&self, host: &str) -> bool {
        let Some(clean) = normalize_host(host) else {
            return true;
        };
        let is_loop = clean == HOST_LOCALHOST
            || parse_ip_or_numeric_host(&clean).is_some_and(|ip| ip.is_loopback());
        if self.allow_loopback_for_tests && is_loop {
            return false;
        }
        is_ssrf_blocked_hostname(&clean)
            || parse_ip_or_numeric_host(&clean).is_some_and(|ip| is_ssrf_blocked_ip(&ip, false))
    }
    /// Returns `true` when a resolved destination [`IpAddr`] violates SSRF policy.
    #[must_use]
    pub const fn is_resolved_ip_ssrf_blocked(&self, ip: &IpAddr) -> bool {
        if self.allow_loopback_for_tests {
            is_ssrf_blocked_ip_with_options(ip, true)
        } else {
            is_ssrf_blocked_ip(ip, false)
        }
    }

    async fn validate_and_resolve(&self, host: &str, port: u16) -> TargetValidation {
        if self.is_host_ssrf_blocked(host) {
            return TargetValidation::SsrfBlocked(format!("SSRF policy denied host '{host}'"));
        }
        if !self.is_port_allowed(port) {
            return TargetValidation::PolicyBlocked(format!("port {port} is not allowed"));
        }
        if !self.is_domain_allowed(host) {
            return TargetValidation::PolicyBlocked(format!("host '{host}' is not allowlisted"));
        }
        let resolved: Vec<SocketAddr> =
            match timeout(DEFAULT_UPSTREAM_CONNECT_TIMEOUT, lookup_host((host, port))).await {
                Ok(Ok(iter)) => iter.collect(),
                Ok(Err(err)) => {
                    tracing::debug!(error = %err, host, port, "egress proxy DNS lookup failed");
                    return TargetValidation::DnsFailed(format!(
                        "DNS lookup failed for '{host}': {err}"
                    ));
                }
                Err(elapsed) => {
                    tracing::debug!(
                        error = %elapsed,
                        host,
                        port,
                        "egress proxy DNS lookup timed out"
                    );
                    return TargetValidation::DnsTimedOut(format!(
                        "DNS lookup timed out for '{host}'"
                    ));
                }
            };
        for addr in &resolved {
            if self.is_resolved_ip_ssrf_blocked(&addr.ip()) {
                return TargetValidation::SsrfBlocked(format!(
                    "SSRF denied resolved IP '{}' for '{host}'",
                    addr.ip()
                ));
            }
        }
        match resolved.first() {
            Some(&pinned) => TargetValidation::Allowed(pinned),
            None => TargetValidation::DnsFailed(format!("DNS returned no addresses for '{host}'")),
        }
    }
}

fn normalize_host(raw: &str) -> Option<String> {
    let t = raw.trim();
    if t.is_empty()
        || t.bytes()
            .any(|b| b.is_ascii_whitespace() || b.is_ascii_control())
    {
        return None;
    }
    let unb = t
        .strip_prefix('[')
        .and_then(|s| s.strip_suffix(']'))
        .unwrap_or(t);
    let clean = unb.strip_suffix('.').unwrap_or(unb);
    (!clean.is_empty() && !clean.starts_with('.') && !clean.ends_with('.') && !clean.contains(".."))
        .then(|| clean.to_ascii_lowercase())
}

/// Matches `host` against an exact domain (`"crates.io"`) or subdomain wildcard (`"*.github.com"`).
#[must_use]
pub fn domain_matches_pattern(host: &str, pattern: &str) -> bool {
    let Some(clean_host) = normalize_host(host) else {
        return false;
    };
    let trimmed = pattern.trim();
    let clean_pat = trimmed
        .strip_suffix('.')
        .unwrap_or(trimmed)
        .to_ascii_lowercase();
    if clean_pat.is_empty() {
        return false;
    }
    if let Some(base) = clean_pat.strip_prefix(WILDCARD_PREFIX) {
        return !base.is_empty()
            && !base.contains('*')
            && !base.starts_with('.')
            && !base.ends_with('.')
            && parse_ip_or_numeric_host(&clean_host).is_none()
            && clean_host
                .strip_suffix(base)
                .is_some_and(|pre| pre.len() > 1 && pre.ends_with('.'));
    }
    !clean_pat.contains('*') && clean_host == clean_pat
}

/// Handle to a running loopback HTTP/HTTPS `CONNECT` egress proxy.
///
/// Automatically cancels and closes the background listener on [`Drop`].
pub struct SandboxEgressProxyHandle {
    local_addr: SocketAddr,
    metrics: Arc<AtomicEgressMetrics>,
    shutdown_tx: watch::Sender<bool>,
    task_handle: Mutex<Option<JoinHandle<()>>>,
}

impl fmt::Debug for SandboxEgressProxyHandle {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SandboxEgressProxyHandle")
            .field("local_addr", &self.local_addr)
            .field("proxy_url", &self.proxy_url())
            .field("metrics", &self.metrics())
            .finish_non_exhaustive()
    }
}

impl SandboxEgressProxyHandle {
    /// Binds `127.0.0.1:0` and launches the background egress proxy accept loop.
    ///
    /// # Errors
    /// Returns [`SandboxEgressError::Bind`] or [`SandboxEgressError::LocalAddr`] on socket error.
    pub async fn start(policy: SandboxEgressPolicy) -> Result<Self, SandboxEgressError> {
        let listener = TcpListener::bind(LOOPBACK_BIND_ADDR)
            .await
            .map_err(SandboxEgressError::Bind)?;
        let local_addr = listener
            .local_addr()
            .map_err(SandboxEgressError::LocalAddr)?;
        let metrics = Arc::new(AtomicEgressMetrics::default());
        let (shutdown_tx, shutdown_rx) = watch::channel(false);
        let handle = tokio::spawn(run_accept_loop(
            listener,
            Arc::new(policy),
            Arc::clone(&metrics),
            shutdown_rx,
        ));
        Ok(Self {
            local_addr,
            metrics,
            shutdown_tx,
            task_handle: Mutex::new(Some(handle)),
        })
    }
    /// Returns the bound local loopback socket address.
    #[must_use]
    pub const fn local_addr(&self) -> SocketAddr {
        self.local_addr
    }
    /// Returns the loopback proxy URL (`http://127.0.0.1:<port>`).
    #[must_use]
    pub fn proxy_url(&self) -> String {
        format!("{PROXY_URL_PREFIX}{}", self.local_addr.port())
    }
    /// Returns `HTTP_PROXY`, `HTTPS_PROXY`, `ALL_PROXY`, `http_proxy`, `https_proxy`, `NO_PROXY`, and `no_proxy`.
    #[must_use]
    pub fn env_vars(&self) -> Vec<(String, String)> {
        let url = self.proxy_url();
        vec![
            (ENV_HTTP_PROXY.to_owned(), url.clone()),
            (ENV_HTTPS_PROXY.to_owned(), url.clone()),
            (ENV_ALL_PROXY.to_owned(), url.clone()),
            (ENV_HTTP_PROXY_LOWER.to_owned(), url.clone()),
            (ENV_HTTPS_PROXY_LOWER.to_owned(), url),
            (ENV_NO_PROXY.to_owned(), DEFAULT_NO_PROXY_VALUE.to_owned()),
            ("no_proxy".to_owned(), DEFAULT_NO_PROXY_VALUE.to_owned()),
        ]
    }
    /// Returns a snapshot of atomic [`SandboxEgressMetrics`].
    #[must_use]
    pub fn metrics(&self) -> SandboxEgressMetrics {
        SandboxEgressMetrics {
            allowed_requests: self.metrics.allowed.load(Ordering::Relaxed),
            blocked_requests: self.metrics.blocked.load(Ordering::Relaxed),
            ssrf_blocked_requests: self.metrics.ssrf_blocked.load(Ordering::Relaxed),
        }
    }
    /// Signals shutdown and aborts the background accept loop task immediately.
    pub fn shutdown(&self) {
        if let Err(err) = self.shutdown_tx.send(true) {
            tracing::debug!(error = %err, "egress proxy shutdown receiver already closed");
        }
        let handle_opt = {
            let mut guard = match self.task_handle.lock() {
                Ok(g) => g,
                Err(poisoned) => {
                    tracing::warn!(error = %poisoned, "egress proxy task_handle poisoned");
                    poisoned.into_inner()
                }
            };
            guard.take()
        };
        if let Some(handle) = handle_opt {
            handle.abort();
        }
    }
}

impl Drop for SandboxEgressProxyHandle {
    fn drop(&mut self) {
        self.shutdown();
    }
}

enum TargetValidation {
    Allowed(SocketAddr),
    PolicyBlocked(String),
    SsrfBlocked(String),
    DnsFailed(String),
    DnsTimedOut(String),
}

enum HeadReadOutcome {
    Parsed(String, Vec<u8>),
    Closed,
    BadRequest(&'static str),
}

struct ConnectRequest {
    host: String,
    port: u16,
    trailing: Vec<u8>,
}

struct PlainHttpRequest {
    method: String,
    host: String,
    port: u16,
    origin_path: String,
    version: String,
    headers: Vec<(String, String)>,
    has_host_header: bool,
    content_length: Option<u64>,
    has_transfer_encoding: bool,
    trailing: Vec<u8>,
}

enum ParsedProxyRequest {
    Connect(ConnectRequest),
    PlainHttp(PlainHttpRequest),
}

const MAX_CONCURRENT_PROXY_CONNECTIONS: usize = 64;

async fn run_accept_loop(
    listener: TcpListener,
    policy: Arc<SandboxEgressPolicy>,
    metrics: Arc<AtomicEgressMetrics>,
    mut shutdown_rx: watch::Receiver<bool>,
) {
    let mut conns: JoinSet<()> = JoinSet::new();
    let permits = Arc::new(tokio::sync::Semaphore::new(
        MAX_CONCURRENT_PROXY_CONNECTIONS,
    ));
    loop {
        while let Some(res) = conns.try_join_next() {
            if let Err(err) = res {
                tracing::debug!(error = %err, "egress proxy task join error");
            }
        }
        tokio::select! {
            biased;
            changed = shutdown_rx.changed() => {
                if let Err(err) = changed { tracing::debug!(error = %err, "egress proxy shutdown closed"); }
                break;
            }
            accepted = listener.accept() => match accepted {
                Ok((stream, peer)) => {
                    match Arc::clone(&permits).try_acquire_owned() {
                        Ok(permit) => {
                            let (p, m) = (Arc::clone(&policy), Arc::clone(&metrics));
                            conns.spawn(async move {
                                let _guard = permit;
                                handle_client(stream, peer, p, m).await;
                            });
                        }
                        Err(err) => {
                            tracing::warn!(error = %err, %peer, "egress proxy connection limit reached; dropping");
                        }
                    }
                }
                Err(err) => { tracing::warn!(error = %err, "egress proxy accept failed"); sleep(ACCEPT_ERROR_BACKOFF).await; }
            },
        }
    }
    conns.abort_all();
}

async fn handle_client(
    mut client: TcpStream,
    peer: SocketAddr,
    policy: Arc<SandboxEgressPolicy>,
    metrics: Arc<AtomicEgressMetrics>,
) {
    let (head, trailing) = match read_http_head(&mut client, peer).await {
        HeadReadOutcome::Parsed(h, t) => (h, t),
        HeadReadOutcome::Closed => return,
        HeadReadOutcome::BadRequest(msg) => {
            write_http_error(&mut client, STATUS_400_BAD_REQUEST, msg).await;
            return;
        }
    };
    match parse_proxy_request(&head, trailing) {
        Ok(ParsedProxyRequest::Connect(req)) => {
            handle_connect(&mut client, &req, &policy, &metrics).await;
        }
        Ok(ParsedProxyRequest::PlainHttp(req)) => {
            handle_plain_http(&mut client, &req, &policy, &metrics).await;
        }
        Err(reason) => {
            tracing::debug!(%peer, reason, "egress proxy rejected malformed request");
            write_http_error(&mut client, STATUS_400_BAD_REQUEST, &reason).await;
        }
    }
}

async fn read_http_head(client: &mut TcpStream, peer: SocketAddr) -> HeadReadOutcome {
    let (mut buf, mut chunk) = (
        Vec::with_capacity(READ_CHUNK_BYTES),
        [0_u8; READ_CHUNK_BYTES],
    );
    loop {
        if let Some(end) = find_header_end(&buf) {
            let Some(head_slice) = buf.get(..end) else {
                return HeadReadOutcome::BadRequest("header overflow");
            };
            let head = match std::str::from_utf8(head_slice) {
                Ok(s) => s.to_owned(),
                Err(err) => {
                    tracing::debug!(%peer, error = %err, "non-UTF-8 proxy headers");
                    return HeadReadOutcome::BadRequest("malformed UTF-8 headers");
                }
            };
            let trailing = buf
                .get(end.saturating_add(HEADER_END_DELIM.len())..)
                .map_or_else(Vec::new, <[u8]>::to_vec);
            return HeadReadOutcome::Parsed(head, trailing);
        }
        if buf.len() >= MAX_PROXY_REQUEST_HEAD_BYTES {
            return HeadReadOutcome::BadRequest("request headers exceeded limit");
        }
        let cap = MAX_PROXY_REQUEST_HEAD_BYTES
            .saturating_sub(buf.len())
            .min(chunk.len());
        let Some(slice) = chunk.get_mut(..cap) else {
            return HeadReadOutcome::BadRequest("header overflow");
        };
        let n = match timeout(DEFAULT_HEADER_READ_TIMEOUT, client.read(slice)).await {
            Ok(Ok(0)) => return HeadReadOutcome::Closed,
            Ok(Ok(bytes)) => bytes,
            Ok(Err(err)) => {
                tracing::debug!(%peer, error = %err, "egress proxy read failed");
                return HeadReadOutcome::Closed;
            }
            Err(elapsed) => {
                tracing::debug!(%peer, error = %elapsed, "header read timed out");
                return HeadReadOutcome::BadRequest("header read timed out");
            }
        };
        let Some(received) = slice.get(..n) else {
            return HeadReadOutcome::BadRequest("header overflow");
        };
        buf.extend_from_slice(received);
    }
}

fn find_header_end(buf: &[u8]) -> Option<usize> {
    buf.windows(HEADER_END_DELIM.len())
        .position(|w| w == HEADER_END_DELIM)
}

fn validate_header_line(line: &str) -> Result<(&str, &str), String> {
    let Some((raw_name, raw_val)) = line.split_once(':') else {
        return Err("malformed HTTP header".to_owned());
    };
    let (name, val) = (raw_name.trim(), raw_val.trim());
    if name.is_empty()
        || name
            .bytes()
            .any(|b| b.is_ascii_whitespace() || b.is_ascii_control())
        || val.bytes().any(|b| matches!(b, b'\r' | b'\n' | b'\0'))
    {
        return Err("invalid characters in HTTP header".to_owned());
    }
    Ok((name, val))
}

fn parse_proxy_request(head: &str, trailing: Vec<u8>) -> Result<ParsedProxyRequest, String> {
    let mut lines = head.split(CRLF);
    let req_line = lines
        .next()
        .ok_or_else(|| "missing HTTP request line".to_owned())?;
    let mut parts = req_line.split(' ');
    let method = parts
        .next()
        .filter(|s| !s.is_empty())
        .ok_or_else(|| "missing method".to_owned())?;
    let target = parts
        .next()
        .filter(|s| !s.is_empty())
        .ok_or_else(|| "missing target".to_owned())?;
    let version = parts
        .next()
        .filter(|s| !s.is_empty())
        .ok_or_else(|| "missing version".to_owned())?;
    if parts.next().is_some() || !method.bytes().all(|b| b.is_ascii_uppercase()) {
        return Err("invalid HTTP request line".to_owned());
    }
    if !HTTP_VERSIONS.contains(&version) {
        return Err(format!("unsupported HTTP version '{version}'"));
    }
    if method == METHOD_CONNECT {
        for line in lines.filter(|l| !l.is_empty()) {
            let (_n, _v) = validate_header_line(line)?;
        }
        let (host, port) = parse_authority(target, None)?;
        return Ok(ParsedProxyRequest::Connect(ConnectRequest {
            host,
            port,
            trailing,
        }));
    }
    let (host, port, origin_path) = parse_absolute_http_target(target)?;
    let (mut headers, mut has_host, mut content_len, mut has_te) = (Vec::new(), false, None, false);
    for line in lines.filter(|l| !l.is_empty()) {
        let (name, value) = validate_header_line(line)?;
        if STRIPPED_HOP_HEADERS
            .iter()
            .any(|h| name.eq_ignore_ascii_case(h))
        {
            continue;
        }
        if name.eq_ignore_ascii_case(HEADER_HOST) {
            let (h, p) = parse_authority(value, Some(DEFAULT_EGRESS_HTTP_PORT))?;
            if !h.eq_ignore_ascii_case(&host) || p != port {
                return Err("Host header mismatch".to_owned());
            }
            has_host = true;
        } else if name.eq_ignore_ascii_case(HEADER_CONTENT_LENGTH) {
            let len = value
                .parse::<u64>()
                .map_err(|e| format!("invalid Content-Length: {e}"))?;
            if let Some(prev) = content_len
                && prev != len
            {
                return Err("conflicting Content-Length".to_owned());
            }
            content_len = Some(len);
        } else if name.eq_ignore_ascii_case(HEADER_TRANSFER_ENCODING) {
            has_te = true;
        }
        headers.push((name.to_owned(), value.to_owned()));
    }
    if has_te && content_len.is_some() {
        return Err("both Transfer-Encoding and Content-Length present".to_owned());
    }
    Ok(ParsedProxyRequest::PlainHttp(PlainHttpRequest {
        method: method.to_owned(),
        host,
        port,
        origin_path,
        version: version.to_owned(),
        headers,
        has_host_header: has_host,
        content_length: content_len,
        has_transfer_encoding: has_te,
        trailing,
    }))
}

fn parse_absolute_http_target(target: &str) -> Result<(String, u16, String), String> {
    if !target
        .get(..HTTP_SCHEME_PREFIX.len())
        .is_some_and(|p| p.eq_ignore_ascii_case(HTTP_SCHEME_PREFIX))
    {
        return Err("plain HTTP proxy target must use http:// URI".to_owned());
    }
    let rest = target
        .get(HTTP_SCHEME_PREFIX.len()..)
        .ok_or_else(|| "missing authority".to_owned())?;
    if rest
        .bytes()
        .any(|b| b.is_ascii_whitespace() || b.is_ascii_control() || b == b'\\')
    {
        return Err("request target contains forbidden characters".to_owned());
    }
    let before_frag = rest.split_once('#').map_or(rest, |(lhs, _frag)| lhs);
    let (authority, origin_path) = match before_frag.find(['/', '?']) {
        Some(idx) => {
            let (auth, tail) = (
                before_frag.get(..idx).unwrap_or(before_frag),
                before_frag.get(idx..).unwrap_or(ROOT_PATH),
            );
            (
                auth,
                if tail.starts_with('?') {
                    format!("{ROOT_PATH}{tail}")
                } else {
                    tail.to_owned()
                },
            )
        }
        None => (before_frag, ROOT_PATH.to_owned()),
    };
    let (host, port) = parse_authority(authority, Some(DEFAULT_EGRESS_HTTP_PORT))?;
    Ok((host, port, origin_path))
}

fn parse_authority(authority: &str, default_port: Option<u16>) -> Result<(String, u16), String> {
    let trimmed = authority.trim();
    if trimmed.is_empty()
        || trimmed.contains(['@', '/', '\\'])
        || trimmed
            .bytes()
            .any(|b| b.is_ascii_whitespace() || b.is_ascii_control())
    {
        return Err("invalid authority in proxy request".to_owned());
    }
    let parse_port = |raw: &str| -> Result<u16, String> {
        let p = raw
            .parse::<u16>()
            .map_err(|e| format!("invalid TCP port '{raw}': {e}"))?;
        if p == 0 {
            Err("TCP port 0 is forbidden".to_owned())
        } else {
            Ok(p)
        }
    };
    if let Some(after_open) = trimmed.strip_prefix('[') {
        let Some((ipv6, tail)) = after_open.split_once(']') else {
            return Err("unclosed IPv6 bracket".to_owned());
        };
        if let Err(err) = Ipv6Addr::from_str(ipv6) {
            return Err(format!("invalid IPv6 authority: {err}"));
        }
        let port = if tail.is_empty() {
            default_port.ok_or_else(|| "missing port in CONNECT authority".to_owned())?
        } else {
            parse_port(
                tail.strip_prefix(':')
                    .ok_or_else(|| "malformed IPv6 port".to_owned())?,
            )?
        };
        return Ok((ipv6.to_ascii_lowercase(), port));
    }
    if let Some((h, p)) = trimmed.split_once(':') {
        if h.is_empty() || p.contains(':') {
            return Err("invalid host:port authority".to_owned());
        }
        return Ok((h.to_ascii_lowercase(), parse_port(p)?));
    }
    Ok((
        trimmed.to_ascii_lowercase(),
        default_port.ok_or_else(|| "missing port in CONNECT authority".to_owned())?,
    ))
}

async fn write_slices_and_flush(stream: &mut TcpStream, slices: &[&[u8]]) -> std::io::Result<()> {
    for slice in slices {
        if !slice.is_empty() {
            stream.write_all(slice).await?;
        }
    }
    stream.flush().await
}

async fn shutdown_logged(stream: &mut TcpStream, context: &str) {
    if let Err(err) = stream.shutdown().await {
        tracing::debug!(error = %err, context, "egress proxy stream shutdown failed");
    }
}

async fn resolve_and_connect(
    client: &mut TcpStream,
    host: &str,
    port: u16,
    policy: &SandboxEgressPolicy,
    metrics: &AtomicEgressMetrics,
) -> Option<TcpStream> {
    let pinned = match policy.validate_and_resolve(host, port).await {
        TargetValidation::Allowed(addr) => addr,
        TargetValidation::SsrfBlocked(reason) => {
            metrics.blocked.fetch_add(1, Ordering::Relaxed);
            metrics.ssrf_blocked.fetch_add(1, Ordering::Relaxed);
            write_http_error(client, STATUS_403_FORBIDDEN, &reason).await;
            return None;
        }
        TargetValidation::PolicyBlocked(reason) => {
            metrics.blocked.fetch_add(1, Ordering::Relaxed);
            write_http_error(client, STATUS_403_FORBIDDEN, &reason).await;
            return None;
        }
        TargetValidation::DnsFailed(reason) => {
            write_http_error(client, STATUS_502_BAD_GATEWAY, &reason).await;
            return None;
        }
        TargetValidation::DnsTimedOut(reason) => {
            write_http_error(client, STATUS_504_GATEWAY_TIMEOUT, &reason).await;
            return None;
        }
    };
    match timeout(DEFAULT_UPSTREAM_CONNECT_TIMEOUT, TcpStream::connect(pinned)).await {
        Ok(Ok(stream)) => {
            metrics.allowed.fetch_add(1, Ordering::Relaxed);
            Some(stream)
        }
        Ok(Err(err)) => {
            tracing::debug!(error = %err, %pinned, "egress proxy upstream connect failed");
            write_http_error(
                client,
                STATUS_502_BAD_GATEWAY,
                &format!("connect failed: {err}"),
            )
            .await;
            None
        }
        Err(elapsed) => {
            tracing::debug!(error = %elapsed, %pinned, "egress proxy upstream connect timed out");
            write_http_error(
                client,
                STATUS_504_GATEWAY_TIMEOUT,
                "upstream TCP connect timed out",
            )
            .await;
            None
        }
    }
}

async fn handle_connect(
    client: &mut TcpStream,
    req: &ConnectRequest,
    policy: &SandboxEgressPolicy,
    metrics: &AtomicEgressMetrics,
) {
    if let Some(mut upstream) =
        resolve_and_connect(client, &req.host, req.port, policy, metrics).await
    {
        if let Err(err) = write_slices_and_flush(client, &[STATUS_200_ESTABLISHED.as_bytes()]).await
        {
            tracing::debug!(error = %err, host = req.host, "failed sending CONNECT 200");
            return;
        }
        if !req.trailing.is_empty()
            && let Err(err) = write_slices_and_flush(&mut upstream, &[&req.trailing]).await
        {
            tracing::debug!(error = %err, host = req.host, "failed forwarding early CONNECT bytes");
            return;
        }
        if let Err(err) = copy_bidirectional(client, &mut upstream).await {
            tracing::debug!(error = %err, host = req.host, "CONNECT tunnel relay ended");
        }
    }
}

async fn handle_plain_http(
    client: &mut TcpStream,
    req: &PlainHttpRequest,
    policy: &SandboxEgressPolicy,
    metrics: &AtomicEgressMetrics,
) {
    if let Some(mut upstream) =
        resolve_and_connect(client, &req.host, req.port, policy, metrics).await
    {
        let head = build_origin_request_head(req);
        let trailing_slice: &[u8] = if req.has_transfer_encoding {
            &req.trailing
        } else if let Some(total) = req.content_length
            && total > 0
        {
            let clamp =
                usize::try_from(total).map_or(req.trailing.len(), |n| n.min(req.trailing.len()));
            req.trailing.get(..clamp).unwrap_or(&req.trailing)
        } else {
            &[]
        };
        if let Err(err) =
            write_slices_and_flush(&mut upstream, &[head.as_bytes(), trailing_slice]).await
        {
            tracing::debug!(error = %err, host = req.host, "failed forwarding HTTP request");
            return;
        }
        if req.has_transfer_encoding {
            if let Err(err) = copy_bidirectional(client, &mut upstream).await {
                tracing::debug!(error = %err, host = req.host, "chunked HTTP proxy relay ended");
            }
            return;
        }
        if let Some(total) = req.content_length
            && total > 0
        {
            let sent = u64::try_from(req.trailing.len()).unwrap_or_else(|err| {
                tracing::warn!(error = %err, "trailing length overflowed u64");
                total
            });
            let remaining = total.saturating_sub(sent);
            if remaining > 0 {
                let mut limited = AsyncReadExt::take(&mut *client, remaining);
                if let Err(err) = copy(&mut limited, &mut upstream).await {
                    tracing::debug!(error = %err, host = req.host, "failed relaying HTTP body");
                    return;
                }
            }
        }
        shutdown_logged(&mut upstream, "upstream write half").await;
        if let Err(err) = copy(&mut upstream, client).await {
            tracing::debug!(error = %err, host = req.host, "failed relaying upstream response");
        }
        shutdown_logged(client, "client response half").await;
    }
}

fn build_origin_request_head(req: &PlainHttpRequest) -> String {
    let mut out = String::with_capacity(ORIGIN_HEAD_CAPACITY);
    for p in [
        req.method.as_str(),
        " ",
        req.origin_path.as_str(),
        " ",
        req.version.as_str(),
        CRLF,
    ] {
        out.push_str(p);
    }
    if !req.has_host_header {
        let br = if req.host.contains(':') && !req.host.starts_with('[') {
            format!("[{}]", req.host)
        } else {
            req.host.clone()
        };
        let hdr = if req.port == DEFAULT_EGRESS_HTTP_PORT {
            br
        } else {
            format!("{br}:{}", req.port)
        };
        for p in [HEADER_HOST_CANONICAL, HEADER_SEP, hdr.as_str(), CRLF] {
            out.push_str(p);
        }
    }
    for (name, val) in &req.headers {
        for p in [name.as_str(), HEADER_SEP, val.as_str(), CRLF] {
            out.push_str(p);
        }
    }
    out.push_str(CONNECTION_CLOSE_LINE);
    out.push_str(CRLF);
    out
}

async fn write_http_error(stream: &mut TcpStream, status_line: &str, body: &str) {
    let resp = format!(
        "{status_line}{CRLF}Content-Type: {CONTENT_TYPE_TEXT_PLAIN}{CRLF}Content-Length: {}{CRLF}{CONNECTION_CLOSE_LINE}{CRLF}{body}",
        body.len()
    );
    if let Err(err) = write_slices_and_flush(stream, &[resp.as_bytes()]).await {
        tracing::debug!(error = %err, status_line, "failed writing proxy error response");
    }
    shutdown_logged(stream, status_line).await;
}

#[cfg(test)]
mod tests {
    use std::net::Ipv4Addr;

    use super::*;

    #[test]
    fn domain_matching_and_ssrf_checks() {
        let policy = SandboxEgressPolicy::new(vec![
            "crates.io".to_owned(),
            "*.github.com".to_owned(),
            "*.crates.io".to_owned(),
        ]);
        for ok in [
            "crates.io",
            "CRATES.IO.",
            "api.github.com",
            "index.crates.io",
        ] {
            assert!(policy.is_domain_allowed(ok), "expected allowed: {ok}");
        }
        for bad in [
            "evilgithub.com",
            "notcrates.io",
            "github.com",
            "169.254.169.254",
        ] {
            assert!(!policy.is_domain_allowed(bad), "expected rejected: {bad}");
        }
        for ssrf in [
            "169.254.169.254",
            "metadata.google.internal",
            "127.0.0.1",
            "10.0.0.1",
        ] {
            assert!(
                policy.is_host_ssrf_blocked(ssrf),
                "expected SSRF blocked: {ssrf}"
            );
        }
        assert!(!policy.is_host_ssrf_blocked("crates.io"));
        let (meta, loop_ip, rfc1918, public) = (
            IpAddr::V4(Ipv4Addr::new(169, 254, 169, 254)),
            IpAddr::V4(Ipv4Addr::LOCALHOST),
            IpAddr::V4(Ipv4Addr::new(192, 168, 1, 10)),
            IpAddr::V4(Ipv4Addr::new(93, 184, 216, 34)),
        );
        assert!(
            policy.is_resolved_ip_ssrf_blocked(&meta)
                && policy.is_resolved_ip_ssrf_blocked(&loop_ip)
                && policy.is_resolved_ip_ssrf_blocked(&rfc1918)
        );
        assert!(!policy.is_resolved_ip_ssrf_blocked(&public));
        let test_policy = policy.with_loopback_for_tests(true);
        assert!(!test_policy.is_resolved_ip_ssrf_blocked(&loop_ip));
        assert!(
            test_policy.is_resolved_ip_ssrf_blocked(&meta)
                && test_policy.is_resolved_ip_ssrf_blocked(&rfc1918)
        );
    }

    async fn spawn_echo_server() -> Result<(SocketAddr, JoinHandle<()>), std::io::Error> {
        let listener = TcpListener::bind(LOOPBACK_BIND_ADDR).await?;
        let addr = listener.local_addr()?;
        let task = tokio::spawn(async move {
            loop {
                let (mut sock, _peer) = match listener.accept().await {
                    Ok(pair) => pair,
                    Err(err) => {
                        tracing::debug!(error = %err, "echo accept stopped");
                        break;
                    }
                };
                tokio::spawn(async move {
                    let mut buf = [0_u8; READ_CHUNK_BYTES];
                    match sock.read(&mut buf).await {
                        Ok(n) if n > 0 => {
                            if let Some(received) = buf.get(..n) {
                                let reply = if received.starts_with(b"GET ") {
                                    let req = String::from_utf8_lossy(received);
                                    let body =
                                        format!("ECHO:{}", req.lines().next().unwrap_or("MISSING"));
                                    format!("HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len()).into_bytes()
                                } else {
                                    let mut out = b"TUNNEL:".to_vec();
                                    out.extend_from_slice(received);
                                    out
                                };
                                if let Err(err) = write_slices_and_flush(&mut sock, &[&reply]).await
                                {
                                    tracing::debug!(error = %err, "echo write failed");
                                }
                            }
                        }
                        Ok(_) => {}
                        Err(err) => tracing::debug!(error = %err, "echo read failed"),
                    }
                    shutdown_logged(&mut sock, "echo server").await;
                });
            }
        });
        Ok((addr, task))
    }

    async fn send_and_read(addr: SocketAddr, payload: &[u8]) -> Result<String, std::io::Error> {
        let mut s = TcpStream::connect(addr).await?;
        write_slices_and_flush(&mut s, &[payload]).await?;
        let mut out = Vec::new();
        s.read_to_end(&mut out).await?;
        Ok(String::from_utf8_lossy(&out).into_owned())
    }

    #[tokio::test]
    async fn live_proxy_get_connect_blocks_disallowed_ssrf_and_closes_on_drop()
    -> Result<(), Box<dyn std::error::Error>> {
        let (echo_addr, echo_task) = spawn_echo_server().await?;
        let port = echo_addr.port();
        let policy = SandboxEgressPolicy::new(vec!["127.0.0.1".to_owned()])
            .with_ports(vec![
                DEFAULT_EGRESS_HTTP_PORT,
                DEFAULT_EGRESS_HTTPS_PORT,
                port,
            ])
            .with_loopback_for_tests(true);

        let proxy_addr = {
            let proxy = SandboxEgressProxyHandle::start(policy).await?;
            let (addr, url, envs) = (proxy.local_addr(), proxy.proxy_url(), proxy.env_vars());
            assert!(url.starts_with(PROXY_URL_PREFIX));
            for key in [
                ENV_HTTP_PROXY,
                ENV_HTTPS_PROXY,
                ENV_ALL_PROXY,
                ENV_HTTP_PROXY_LOWER,
                ENV_HTTPS_PROXY_LOWER,
            ] {
                assert!(envs.iter().any(|(k, v)| k == key && v == &url));
            }
            assert!(
                envs.iter()
                    .any(|(k, v)| k == ENV_NO_PROXY && v == DEFAULT_NO_PROXY_VALUE)
            );

            let get_req = format!(
                "GET http://127.0.0.1:{port}/ping?ok=1 HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\n\r\n"
            );
            let get_resp = send_and_read(addr, get_req.as_bytes()).await?;
            assert!(
                get_resp.starts_with("HTTP/1.1 200 OK")
                    && get_resp.contains("ECHO:GET /ping?ok=1 HTTP/1.1")
            );

            let mut tunnel = TcpStream::connect(addr).await?;
            let connect_req =
                format!("CONNECT 127.0.0.1:{port} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\n\r\n");
            write_slices_and_flush(&mut tunnel, &[connect_req.as_bytes()]).await?;
            let (mut head, mut chunk) = (Vec::new(), [0_u8; 64]);
            while find_header_end(&head).is_none() {
                let n = tunnel.read(&mut chunk).await?;
                assert!(n > 0, "EOF before CONNECT 200");
                head.extend_from_slice(chunk.get(..n).ok_or("bad slice")?);
            }
            assert!(
                String::from_utf8_lossy(&head).starts_with("HTTP/1.1 200 Connection Established")
            );
            write_slices_and_flush(&mut tunnel, &[b"HELLO_TUNNEL"]).await?;
            let mut reply = Vec::new();
            tunnel.read_to_end(&mut reply).await?;
            assert_eq!(String::from_utf8_lossy(&reply), "TUNNEL:HELLO_TUNNEL");

            let blocked = send_and_read(
                addr,
                b"GET http://evil.example.com/x HTTP/1.1\r\nHost: evil.example.com\r\n\r\n",
            )
            .await?;
            assert!(blocked.starts_with(STATUS_403_FORBIDDEN));
            assert_eq!(
                proxy.metrics(),
                SandboxEgressMetrics {
                    allowed_requests: 2,
                    blocked_requests: 1,
                    ssrf_blocked_requests: 0
                }
            );

            let ssrf = send_and_read(addr, b"GET http://169.254.169.254/latest/meta-data/ HTTP/1.1\r\nHost: 169.254.169.254\r\n\r\n").await?;
            assert!(ssrf.starts_with(STATUS_403_FORBIDDEN));
            assert_eq!(
                proxy.metrics(),
                SandboxEgressMetrics {
                    allowed_requests: 2,
                    blocked_requests: 2,
                    ssrf_blocked_requests: 1
                }
            );
            addr
        };

        let mut closed = false;
        for _ in 0..25 {
            if TcpStream::connect(proxy_addr).await.is_err() {
                closed = true;
                break;
            }
            sleep(Duration::from_millis(10)).await;
        }
        assert!(closed, "egress proxy listener remained open after Drop");
        echo_task.abort();
        Ok(())
    }
}
