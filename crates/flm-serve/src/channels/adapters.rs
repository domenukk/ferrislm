//! Official messaging protocol adapters (`TelegramPollingAdapter`, `SlackSocketModeAdapter`,
//! `DiscordGatewayAdapter`, `GenericWebhookChannelAdapter`) (`Track L138.F.1`).

#![forbid(unsafe_code)]

use std::{future::Future, pin::Pin};

use base64::Engine as _;
use serde::{Deserialize, Deserializer, Serialize};
use tokio::{
    io::{AsyncReadExt, AsyncWriteExt},
    net::TcpStream,
};

use super::{ChannelDispatchError, ChannelKind, OutboundChannelCard};

/// Default official Telegram Bot API base URL (`"https://api.telegram.org"`).
pub const DEFAULT_TELEGRAM_API_BASE_URL: &str = "https://api.telegram.org";

/// Boxed future returned by [`ChannelAdapter`] async transport methods.
pub type ChannelAdapterFuture<'a, T> =
    Pin<Box<dyn Future<Output = Result<T, ChannelDispatchError>> + Send + 'a>>;

/// Unified trait implemented by all four official messaging channel adapters (`L138.F.1`).
pub trait ChannelAdapter: Send + Sync {
    /// Returns the [`ChannelKind`] handled by this adapter.
    fn kind(&self) -> ChannelKind;
    /// Validates that the adapter configuration has a non-empty `allowed_sender_ids` allowlist.
    ///
    /// # Errors
    /// Returns [`ChannelDispatchError::Config`] when `allowed_sender_ids` is empty.
    fn validate(&self) -> Result<(), ChannelDispatchError>;
    /// Returns `true` if `sender_id` is authorized by this adapter's `allowed_sender_ids`.
    fn is_sender_allowed(&self, sender_id: &str) -> bool;
    /// Returns the minimum interval in milliseconds between streaming message edits.
    fn edit_debounce_ms(&self) -> u64;
    /// Formats an [`OutboundChannelCard`] into the protocol-native wire JSON payload.
    fn format_outbound_card_payload(&self, card: &OutboundChannelCard) -> serde_json::Value;
    /// Sends an [`OutboundChannelCard`] over the adapter's transport.
    fn send_card<'a>(
        &'a self,
        card: &'a OutboundChannelCard,
    ) -> ChannelAdapterFuture<'a, serde_json::Value>;
    /// Handles an interactive button callback from `sender_id`.
    ///
    /// # Errors
    /// Returns [`ChannelDispatchError::UnauthorizedSender`] if `sender_id` is not in `allowed_sender_ids`.
    fn handle_button_callback(
        &self,
        sender_id: &str,
        callback_data: &str,
    ) -> Result<super::CallbackResolution, ChannelDispatchError>;
}

#[derive(Deserialize)]
#[serde(untagged)]
enum StringOrInt {
    Str(String),
    Int(i64),
    Uint(u64),
}

impl StringOrInt {
    fn into_string(self) -> String {
        match self {
            Self::Str(s) => s,
            Self::Int(n) => n.to_string(),
            Self::Uint(n) => n.to_string(),
        }
    }
}

pub(crate) fn deserialize_string_or_int<'de, D: Deserializer<'de>>(
    d: D,
) -> Result<String, D::Error> {
    StringOrInt::deserialize(d).map(StringOrInt::into_string)
}

pub(crate) fn deserialize_opt_string_or_int<'de, D: Deserializer<'de>>(
    d: D,
) -> Result<Option<String>, D::Error> {
    Option::<StringOrInt>::deserialize(d).map(|opt| opt.map(StringOrInt::into_string))
}

pub(crate) fn json_str<'a>(val: &'a serde_json::Value, key: &str) -> &'a str {
    val.get(key)
        .and_then(serde_json::Value::as_str)
        .unwrap_or("")
}

pub(crate) fn json_opt_string(val: &serde_json::Value, key: &str) -> Option<String> {
    val.get(key)
        .and_then(serde_json::Value::as_str)
        .map(ToOwned::to_owned)
}

#[derive(Debug, Serialize)]
struct EmptyOkAck {
    ok: bool,
}

pub(crate) fn serialize_channel_value<T: Serialize>(
    value: &T,
    context: &'static str,
) -> serde_json::Value {
    match serde_json::to_value(value) {
        Ok(val) => val,
        Err(err) => {
            tracing::error!(error = %err, context, "failed to serialize channel wire payload");
            serde_json::Value::Object(serde_json::Map::new())
        }
    }
}

pub(crate) fn try_serialize_channel_value<T: Serialize>(
    channel: ChannelKind,
    value: &T,
) -> Result<serde_json::Value, ChannelDispatchError> {
    serde_json::to_value(value)
        .map_err(|err| transport_err(channel, format!("serialize wire payload failed: {err}")))
}

pub(crate) fn transport_err(
    channel: ChannelKind,
    reason: impl Into<String>,
) -> ChannelDispatchError {
    ChannelDispatchError::Transport {
        channel,
        reason: reason.into(),
    }
}

static TRUSTED_CHANNEL_ROOT_CERTS: std::sync::OnceLock<std::sync::Mutex<Vec<Vec<u8>>>> =
    std::sync::OnceLock::new();

/// Registers a trusted root CA certificate (DER-encoded) for channel adapter HTTPS connections (`L166.B.4`).
pub fn register_channel_trusted_root_cert_der(cert_der: Vec<u8>) {
    let lock = TRUSTED_CHANNEL_ROOT_CERTS.get_or_init(|| std::sync::Mutex::new(Vec::new()));
    let mut guard = match lock.lock() {
        Ok(g) => g,
        Err(p) => p.into_inner(),
    };
    if !guard.iter().any(|c| c == &cert_der) {
        guard.push(cert_der);
    }
}

pub(crate) async fn http_json_request(
    channel: ChannelKind,
    method: &str,
    url: &str,
    body_opt: Option<&serde_json::Value>,
) -> Result<serde_json::Value, ChannelDispatchError> {
    http_json_request_with_auth(channel, method, url, None, body_opt).await
}

/// Maximum allowed HTTP/HTTPS response body size (`2 MiB`) for outbound channel adapter calls (`B-08`).
pub const MAX_CHANNEL_HTTP_RESPONSE_BYTES: usize = 2 * 1024 * 1024;

struct HttpEndpointTarget {
    is_tls: bool,
    host_port: String,
    path: String,
    host: String,
    addr: std::net::SocketAddr,
}

async fn parse_and_resolve_http_endpoint_target(
    channel: ChannelKind,
    url: &str,
) -> Result<HttpEndpointTarget, ChannelDispatchError> {
    let trimmed = url.trim();
    if trimmed.is_empty() || trimmed.bytes().any(|b| b <= 0x20 || b == 0x7f) {
        return Err(transport_err(
            channel,
            "channel endpoint URL contains invalid control characters or whitespace",
        ));
    }
    let lower = trimmed.to_ascii_lowercase();
    let (is_tls, stripped) = if lower.starts_with("https://") {
        (true, trimmed.get(8..).unwrap_or(""))
    } else if lower.starts_with("http://") {
        (false, trimmed.get(7..).unwrap_or(""))
    } else {
        return Err(transport_err(
            channel,
            format!("expected http:// or https:// URL, got '{url}'"),
        ));
    };
    let (authority, path) = match stripped.split_once('/') {
        Some((hp, rest)) => (hp, format!("/{rest}")),
        None => (stripped, "/".to_owned()),
    };
    if authority.is_empty() || authority.contains('@') || authority.contains('\\') {
        return Err(transport_err(
            channel,
            "channel endpoint URL contains invalid authority or forbidden userinfo",
        ));
    }
    let default_port = if is_tls { 443u16 } else { 80u16 };
    let (host, port, host_port) = if let Some(rest) = authority.strip_prefix('[') {
        let Some((v6_host, after_bracket)) = rest.split_once(']') else {
            return Err(transport_err(channel, "unclosed IPv6 bracket in URL"));
        };
        let port = if let Some(p_str) = after_bracket.strip_prefix(':') {
            p_str
                .parse::<u16>()
                .map_err(|e| transport_err(channel, format!("invalid port: {e}")))?
        } else if after_bracket.is_empty() {
            default_port
        } else {
            return Err(transport_err(
                channel,
                "invalid authority suffix after IPv6 bracket",
            ));
        };
        (v6_host.to_owned(), port, format!("[{v6_host}]:{port}"))
    } else if let Some((h, p_str)) = authority.rsplit_once(':') {
        let port = p_str
            .parse::<u16>()
            .map_err(|e| transport_err(channel, format!("invalid port: {e}")))?;
        (h.to_owned(), port, format!("{h}:{port}"))
    } else {
        (authority.to_owned(), default_port, authority.to_owned())
    };
    if host.is_empty() {
        return Err(transport_err(channel, "channel endpoint host is empty"));
    }

    let is_literal_loopback_ip = host
        .parse::<std::net::IpAddr>()
        .is_ok_and(|ip| ip.is_loopback());
    if !is_tls && !is_literal_loopback_ip {
        return Err(transport_err(
            channel,
            format!("refusing cleartext HTTP channel transport to non-loopback host '{host}'"),
        ));
    }
    if !is_literal_loopback_ip && flm_config::ssrf::is_ssrf_blocked_hostname(&host) {
        return Err(transport_err(
            channel,
            format!("channel endpoint host '{host}' is blocked by SSRF policy"),
        ));
    }

    let addrs: Vec<std::net::SocketAddr> = tokio::net::lookup_host((host.as_str(), port))
        .await
        .map_err(|e| transport_err(channel, format!("DNS resolution failed for '{host}': {e}")))?
        .collect();
    if addrs.is_empty() {
        return Err(transport_err(
            channel,
            format!("channel endpoint host '{host}' resolved to zero addresses"),
        ));
    }
    for addr in &addrs {
        if !is_literal_loopback_ip && flm_config::ssrf::is_non_global_ip(&addr.ip()) {
            return Err(transport_err(
                channel,
                format!(
                    "channel endpoint host '{host}' resolved to SSRF-blocked IP '{}'",
                    addr.ip()
                ),
            ));
        }
    }
    let Some(&first_addr) = addrs.first() else {
        return Err(transport_err(channel, "no resolved address available"));
    };
    Ok(HttpEndpointTarget {
        is_tls,
        host_port,
        path,
        host,
        addr: first_addr,
    })
}

#[cfg(all(feature = "client", not(target_arch = "wasm32")))]
async fn read_bounded_reqwest_body(
    channel: ChannelKind,
    url: &str,
    resp: reqwest::Response,
) -> Result<String, ChannelDispatchError> {
    use futures::StreamExt as _;

    if let Some(len) = resp.content_length()
        && len > MAX_CHANNEL_HTTP_RESPONSE_BYTES as u64
    {
        return Err(transport_err(
            channel,
            format!(
                "response Content-Length {len} from '{url}' exceeds {MAX_CHANNEL_HTTP_RESPONSE_BYTES} byte limit"
            ),
        ));
    }
    let mut stream = resp.bytes_stream();
    let mut buf = Vec::new();
    while let Some(chunk_res) = stream.next().await {
        let chunk = chunk_res
            .map_err(|e| transport_err(channel, format!("read HTTPS body failed: {e}")))?;
        if buf.len().saturating_add(chunk.len()) > MAX_CHANNEL_HTTP_RESPONSE_BYTES {
            return Err(transport_err(
                channel,
                format!(
                    "HTTPS response body from '{url}' exceeded {MAX_CHANNEL_HTTP_RESPONSE_BYTES} byte limit"
                ),
            ));
        }
        buf.extend_from_slice(&chunk);
    }
    String::from_utf8(buf)
        .map_err(|e| transport_err(channel, format!("invalid UTF-8 body from '{url}': {e}")))
}

#[cfg(all(feature = "client", not(target_arch = "wasm32")))]
async fn try_reqwest_https_json(
    channel: ChannelKind,
    method: &str,
    url: &str,
    auth_header: Option<&str>,
    body_bytes: &[u8],
    target: &HttpEndpointTarget,
) -> Result<Option<serde_json::Value>, ChannelDispatchError> {
    let has_custom_roots = match TRUSTED_CHANNEL_ROOT_CERTS.get() {
        Some(lock) => match lock.lock() {
            Ok(guard) => !guard.is_empty(),
            Err(poisoned) => !poisoned.into_inner().is_empty(),
        },
        None => false,
    };
    if target.is_tls && !has_custom_roots && !target.addr.ip().is_loopback() {
        crate::cluster_pool::ensure_rustls_crypto_provider();
        let mut builder = reqwest::Client::builder()
            .timeout(std::time::Duration::from_secs(10))
            .redirect(reqwest::redirect::Policy::none());
        if target.host.parse::<std::net::IpAddr>().is_err() {
            builder = builder.resolve(&target.host, target.addr);
        }
        let client = builder
            .build()
            .map_err(|e| transport_err(channel, format!("reqwest build failed: {e}")))?;
        let req_method = reqwest::Method::from_bytes(method.as_bytes())
            .map_err(|e| transport_err(channel, format!("invalid HTTP method: {e}")))?;
        let mut req = client.request(req_method, url);
        if let Some(auth) = auth_header {
            req = req.header("Authorization", auth);
        }
        if !body_bytes.is_empty() {
            req = req
                .header("Content-Type", "application/json")
                .body(body_bytes.to_vec());
        }
        let resp = req
            .send()
            .await
            .map_err(|e| transport_err(channel, format!("HTTPS request to {url} failed: {e}")))?;
        let status_code = resp.status().as_u16();
        let text = read_bounded_reqwest_body(channel, url, resp).await?;
        if !(200..300).contains(&status_code) {
            return Err(transport_err(
                channel,
                format!("HTTP {status_code} from {url}: {}", text.trim()),
            ));
        }
        let trimmed = text.trim();
        if trimmed.is_empty() {
            return Ok(Some(try_serialize_channel_value(
                channel,
                &EmptyOkAck { ok: true },
            )?));
        }
        let val = serde_json::from_str(trimmed)
            .map_err(|e| transport_err(channel, format!("invalid JSON from {url}: {e}")))?;
        return Ok(Some(val));
    }
    Ok(None)
}

async fn send_raw_http_stream(
    channel: ChannelKind,
    target: &HttpEndpointTarget,
    req_header: &str,
    body_bytes: &[u8],
) -> Result<Vec<u8>, ChannelDispatchError> {
    let stream = tokio::time::timeout(
        std::time::Duration::from_secs(10),
        TcpStream::connect(target.addr),
    )
    .await
    .map_err(|_elapsed| transport_err(channel, format!("connect {} timed out", target.addr)))?
    .map_err(|e| transport_err(channel, format!("connect {} failed: {e}", target.addr)))?;

    let mut raw_resp = Vec::new();
    #[cfg(not(target_arch = "wasm32"))]
    if target.is_tls {
        crate::cluster_pool::ensure_rustls_crypto_provider();
        let mut root_store = rustls::RootCertStore::empty();
        if let Some(lock) = TRUSTED_CHANNEL_ROOT_CERTS.get() {
            let guard = match lock.lock() {
                Ok(g) => g,
                Err(p) => p.into_inner(),
            };
            for der in guard.iter() {
                if let Err(err) =
                    root_store.add(rustls_pki_types::CertificateDer::from(der.clone()))
                {
                    tracing::debug!(error = %err, "Failed adding custom channel root cert");
                }
            }
        }
        if root_store.is_empty() {
            const SYSTEM_CA_PATHS: &[&str] = &[
                "/etc/ssl/certs/ca-certificates.crt",
                "/etc/pki/tls/certs/ca-bundle.crt",
                "/etc/ssl/cert.pem",
            ];
            for ca_path in SYSTEM_CA_PATHS {
                let pem_text = match std::fs::read_to_string(ca_path) {
                    Ok(text) => text,
                    Err(err) => {
                        tracing::trace!(error = %err, ca_path, "System CA bundle not readable");
                        continue;
                    }
                };
                let mut cursor = 0usize;
                while let Some(rel_start) = pem_text
                    .get(cursor..)
                    .and_then(|s| s.find(crate::names::PEM_CERT_BEGIN))
                {
                    let body_start = cursor
                        .saturating_add(rel_start)
                        .saturating_add(crate::names::PEM_CERT_BEGIN.len());
                    let Some(rel_end) = pem_text
                        .get(body_start..)
                        .and_then(|s| s.find(crate::names::PEM_CERT_END))
                    else {
                        break;
                    };
                    let body_end = body_start.saturating_add(rel_end);
                    let b64_clean: String = pem_text
                        .get(body_start..body_end)
                        .unwrap_or("")
                        .chars()
                        .filter(|c| !c.is_whitespace())
                        .collect();
                    match base64::engine::general_purpose::STANDARD.decode(&b64_clean) {
                        Ok(der_bytes) => {
                            if let Err(err) =
                                root_store.add(rustls_pki_types::CertificateDer::from(der_bytes))
                            {
                                tracing::trace!(error = %err, "Skipping invalid CA certificate entry");
                            }
                        }
                        Err(err) => {
                            tracing::trace!(error = %err, "Skipping malformed base64 CA certificate entry");
                        }
                    }
                    cursor = body_end.saturating_add(crate::names::PEM_CERT_END.len());
                }
                if !root_store.is_empty() {
                    break;
                }
            }
        }
        let provider = std::sync::Arc::new(rustls::crypto::aws_lc_rs::default_provider());
        let client_cfg = rustls::ClientConfig::builder_with_provider(provider)
            .with_safe_default_protocol_versions()
            .map_err(|e| transport_err(channel, format!("TLS protocol config error: {e}")))?
            .with_root_certificates(root_store)
            .with_no_client_auth();
        let connector = tokio_rustls::TlsConnector::from(std::sync::Arc::new(client_cfg));
        let server_name =
            rustls_pki_types::ServerName::try_from(target.host.clone()).map_err(|e| {
                transport_err(
                    channel,
                    format!("invalid TLS server name '{}': {e}", target.host),
                )
            })?;
        let mut tls_stream = connector.connect(server_name, stream).await.map_err(|e| {
            transport_err(
                channel,
                format!("TLS handshake with {} failed: {e}", target.addr),
            )
        })?;
        tls_stream
            .write_all(req_header.as_bytes())
            .await
            .map_err(|e| transport_err(channel, format!("write TLS headers failed: {e}")))?;
        if !body_bytes.is_empty() {
            tls_stream
                .write_all(body_bytes)
                .await
                .map_err(|e| transport_err(channel, format!("write TLS body failed: {e}")))?;
        }
        tls_stream
            .flush()
            .await
            .map_err(|e| transport_err(channel, format!("TLS flush failed: {e}")))?;
        if let Err(err) = (&mut tls_stream)
            .take(MAX_CHANNEL_HTTP_RESPONSE_BYTES as u64 + 1)
            .read_to_end(&mut raw_resp)
            .await
            && raw_resp.is_empty()
        {
            return Err(transport_err(
                channel,
                format!("read TLS response failed: {err}"),
            ));
        }
        if raw_resp.len() > MAX_CHANNEL_HTTP_RESPONSE_BYTES {
            return Err(transport_err(
                channel,
                format!(
                    "TLS response exceeded {MAX_CHANNEL_HTTP_RESPONSE_BYTES} byte maximum limit"
                ),
            ));
        }
        return Ok(raw_resp);
    }
    let mut tcp = stream;
    tcp.write_all(req_header.as_bytes())
        .await
        .map_err(|e| transport_err(channel, format!("write headers failed: {e}")))?;
    if !body_bytes.is_empty() {
        tcp.write_all(body_bytes)
            .await
            .map_err(|e| transport_err(channel, format!("write body failed: {e}")))?;
    }
    tcp.flush()
        .await
        .map_err(|e| transport_err(channel, format!("flush failed: {e}")))?;
    (&mut tcp)
        .take(MAX_CHANNEL_HTTP_RESPONSE_BYTES as u64 + 1)
        .read_to_end(&mut raw_resp)
        .await
        .map_err(|e| transport_err(channel, format!("read response failed: {e}")))?;
    if raw_resp.len() > MAX_CHANNEL_HTTP_RESPONSE_BYTES {
        return Err(transport_err(
            channel,
            format!("HTTP response exceeded {MAX_CHANNEL_HTTP_RESPONSE_BYTES} byte maximum limit"),
        ));
    }
    Ok(raw_resp)
}

fn parse_http_raw_response(
    channel: ChannelKind,
    url: &str,
    raw_resp: &[u8],
) -> Result<serde_json::Value, ChannelDispatchError> {
    let resp_str = String::from_utf8_lossy(raw_resp);
    let (headers_part, resp_body) = resp_str
        .split_once("\r\n\r\n")
        .or_else(|| resp_str.split_once("\n\n"))
        .ok_or_else(|| transport_err(channel, "missing HTTP header separator"))?;
    let status_line = headers_part.lines().next().unwrap_or("");
    let status_code = status_line
        .split_whitespace()
        .nth(1)
        .and_then(|s| match s.parse::<u16>() {
            Ok(code) => Some(code),
            Err(err) => {
                tracing::debug!(error = %err, raw = %s, "invalid HTTP status code");
                None
            }
        })
        .ok_or_else(|| transport_err(channel, format!("invalid status line '{status_line}'")))?;
    if !(200..300).contains(&status_code) {
        return Err(transport_err(
            channel,
            format!("HTTP {status_code} from {url}: {}", resp_body.trim()),
        ));
    }
    let trimmed_body = resp_body.trim();
    if trimmed_body.is_empty() {
        return try_serialize_channel_value(channel, &EmptyOkAck { ok: true });
    }
    serde_json::from_str(trimmed_body)
        .map_err(|e| transport_err(channel, format!("invalid JSON from {url}: {e}")))
}

pub(crate) async fn http_json_request_with_auth(
    channel: ChannelKind,
    method: &str,
    url: &str,
    auth_header: Option<&str>,
    body_opt: Option<&serde_json::Value>,
) -> Result<serde_json::Value, ChannelDispatchError> {
    let target = parse_and_resolve_http_endpoint_target(channel, url).await?;
    let body_bytes = match body_opt {
        Some(val) => serde_json::to_vec(val)
            .map_err(|e| transport_err(channel, format!("serialize JSON error: {e}")))?,
        None => Vec::new(),
    };

    #[cfg(all(feature = "client", not(target_arch = "wasm32")))]
    if let Some(val) =
        try_reqwest_https_json(channel, method, url, auth_header, &body_bytes, &target).await?
    {
        return Ok(val);
    }

    let auth_line = auth_header.map_or_else(String::new, |a| format!("Authorization: {a}\r\n"));
    let req_header = if body_opt.is_some() {
        format!(
            "{method} {} HTTP/1.1\r\nHost: {}\r\n{auth_line}Content-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            target.path,
            target.host_port,
            body_bytes.len()
        )
    } else {
        format!(
            "{method} {} HTTP/1.1\r\nHost: {}\r\n{auth_line}Connection: close\r\n\r\n",
            target.path, target.host_port
        )
    };

    let raw_resp = send_raw_http_stream(channel, &target, &req_header, &body_bytes).await?;
    parse_http_raw_response(channel, url, &raw_resp)
}

macro_rules! impl_adapter_common_methods {
    ($adapter:ty, $cfg:ty) => {
        impl $adapter {
            /// Shares an existing [`ChannelRouter`] with this adapter.
            #[must_use]
            pub fn with_router(mut self, router: Arc<ChannelRouter>) -> Self {
                self.router = router;
                self
            }

            /// Shares an existing [`ChannelApprovalBridge`] with this adapter.
            #[must_use]
            pub fn with_approval_bridge(mut self, bridge: Arc<ChannelApprovalBridge>) -> Self {
                self.approval_bridge = bridge;
                self
            }

            /// Returns a reference to the adapter configuration.
            #[must_use]
            pub const fn config(&self) -> &$cfg {
                &self.config
            }

            /// Returns a reference to the adapter's [`ChannelRouter`].
            #[must_use]
            pub const fn router(&self) -> &Arc<ChannelRouter> {
                &self.router
            }

            /// Returns a reference to the adapter's [`ChannelApprovalBridge`].
            #[must_use]
            pub const fn approval_bridge(&self) -> &Arc<ChannelApprovalBridge> {
                &self.approval_bridge
            }

            /// Returns all [`OutboundChannelCard`]s emitted by this adapter.
            #[must_use]
            pub fn sent_cards(&self) -> Vec<OutboundChannelCard> {
                lock_or_recover(&self.sent_cards).clone()
            }

            /// Registers a pending [`ApprovalRequest`], dispatches the outbound card, and returns `(card, rx)`.
            ///
            /// # Errors
            /// Returns [`ChannelDispatchError`] if sending the outbound card fails.
            pub async fn send_approval_request(
                &self,
                req: ApprovalRequest,
                chat_id: impl Into<String>,
                thread_id: Option<String>,
            ) -> Result<
                (OutboundChannelCard, oneshot::Receiver<ApprovalGrantScope>),
                ChannelDispatchError,
            > {
                let (card, rx) = self
                    .approval_bridge
                    .register_approval_request(req, chat_id, thread_id);
                let receipt = self.send_card(&card).await?;
                tracing::trace!(?receipt, "dispatched channel approval card");
                Ok((card, rx))
            }

            /// Registers a pending [`UserQuestionRequested`], dispatches the outbound card, and returns `(card, rx)`.
            ///
            /// # Errors
            /// Returns [`ChannelDispatchError`] if sending the outbound card fails.
            pub async fn send_question_request(
                &self,
                question: UserQuestionRequested,
                chat_id: impl Into<String>,
                thread_id: Option<String>,
            ) -> Result<
                (OutboundChannelCard, oneshot::Receiver<UserQuestionAnswer>),
                ChannelDispatchError,
            > {
                let (card, rx) = self
                    .approval_bridge
                    .register_question_request(question, chat_id, thread_id);
                let receipt = self.send_card(&card).await?;
                tracing::trace!(?receipt, "dispatched channel question card");
                Ok((card, rx))
            }
        }
    };
}

pub mod discord;
pub mod slack;
pub mod telegram;
pub mod webhook;

pub use self::{discord::*, slack::*, telegram::*, webhook::*};

impl SlackSocketModeAdapter {
    /// Posts a formatted Block Kit [`OutboundChannelCard`] to a Slack `chat.postMessage` HTTP/HTTPS URL (`L166.B.4`).
    ///
    /// # Errors
    /// Returns [`ChannelDispatchError`] if validation or HTTP/HTTPS transport fails.
    pub async fn post_chat_message(
        &self,
        api_url: &str,
        bot_token: Option<&str>,
        card: &OutboundChannelCard,
    ) -> Result<serde_json::Value, ChannelDispatchError> {
        self.validate()?;
        let payload = Self::format_slack_block_kit_payload(card);
        let auth = bot_token.map(|t| format!("Bearer {t}"));
        http_json_request_with_auth(
            ChannelKind::Slack,
            "POST",
            api_url,
            auth.as_deref(),
            Some(&payload),
        )
        .await
    }
}

impl DiscordGatewayAdapter {
    /// Posts a formatted components [`OutboundChannelCard`] to a Discord webhook or channel messages HTTP/HTTPS URL (`L166.B.4`).
    ///
    /// # Errors
    /// Returns [`ChannelDispatchError`] if validation or HTTP/HTTPS transport fails.
    pub async fn post_channel_message(
        &self,
        api_url: &str,
        bot_token: Option<&str>,
        card: &OutboundChannelCard,
    ) -> Result<serde_json::Value, ChannelDispatchError> {
        self.validate()?;
        let payload = Self::format_discord_components_payload(card);
        let auth = bot_token.map(|t| format!("Bot {t}"));
        http_json_request_with_auth(
            ChannelKind::Discord,
            "POST",
            api_url,
            auth.as_deref(),
            Some(&payload),
        )
        .await
    }
}
