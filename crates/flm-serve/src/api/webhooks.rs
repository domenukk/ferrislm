//! Taint-quarantined inbound HTTP webhook endpoints (`POST /v1/flm/webhooks/{hook_id}`) (`Track L138.B.1`).
//!
//! Enforces `docs/design/personal_assistant_and_channels.md` §1.1 and §3.2:
//! 1. **Constant-time authentication before JSON parsing**: Verifies every inbound request against
//!    [`flm_config::WebhookEndpointConfig`] (`WebhookAuthPolicy::HmacSha256` or `WebhookAuthPolicy::BearerToken`)
//!    using [`crate::auth_keys::constant_time_eq`] over the raw body bytes; returns `404 Not Found` for
//!    unknown/disabled `hook_id` and `401 Unauthorized` on missing or invalid credentials.
//! 2. **Mandatory `<untrusted_tool_output>` quarantine**: Wraps the raw body using
//!    [`flm_agent::security::quarantine_tool_output`] with `(&format!("webhook:{hook_id}"), &raw_body)`.
//! 3. **Automatic `Provenance::Network` `TurnTaint` pre-tainting**: Calls
//!    `TurnTaint::record_untrusted("webhook", Provenance::Network { .. })` so `TurnTaint::check_sink_allowed`
//!    blocks `shell`, `terminal_exec`, `file_write`, and `config_set` unless listed in `allowed_tools_override`.

#![forbid(unsafe_code)]

use std::{
    collections::{BTreeMap, HashSet, VecDeque},
    fmt::Write as _,
    sync::{Arc, Mutex, RwLock},
    time::{SystemTime, UNIX_EPOCH},
};

use axum::{
    Router,
    body::Bytes,
    extract::{Path, State},
    http::{HeaderMap, StatusCode, header::AUTHORIZATION},
    response::{IntoResponse, Json, Response},
    routing::post,
};
pub use flm_agent::security::quarantine_tool_output;
use flm_agent::{AgentInbox, AgentInboxMessage, Provenance, SteerMode, ToolError, TurnTaint};
use flm_config::{
    WebhookAuthPolicy, WebhookEndpointConfig, resolve_secret_from_env_or_local_files,
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::{
    auth_keys::constant_time_eq,
    state::{AppState, TrajectoryStoreAttachment},
};

/// Canonical route pattern for inbound webhooks (`POST /v1/flm/webhooks/{hook_id}`).
pub const ROUTE_INBOUND_WEBHOOK: &str = "/v1/flm/webhooks/{hook_id}";
/// Canonical URL path prefix for inbound webhooks (`/v1/flm/webhooks/`).
pub const PATH_WEBHOOKS_PREFIX: &str = "/v1/flm/webhooks/";
/// Maximum number of recent webhook event envelopes preserved in in-memory event log.
pub const MAX_RECORDED_WEBHOOK_EVENTS: usize = 256;
/// Required HTTP header carrying the Unix epoch timestamp (seconds) covered by webhook HMAC (`B-08`).
pub const HEADER_WEBHOOK_TIMESTAMP: &str = "x-flm-webhook-timestamp";
/// Alternate HTTP header carrying the Unix epoch timestamp (seconds).
pub const HEADER_WEBHOOK_TIMESTAMP_ALT: &str = "x-webhook-timestamp";
/// Required HTTP header carrying a unique per-delivery replay-protection nonce (`B-08`).
pub const HEADER_WEBHOOK_NONCE: &str = "x-flm-webhook-nonce";
/// Maximum allowed clock skew / replay window in seconds (`300s`, `B-08`).
pub const WEBHOOK_TIMESTAMP_TOLERANCE_SECS: u64 = 300;
/// Maximum number of retained webhook delivery nonces in the bounded replay cache (`B-08`).
pub const MAX_WEBHOOK_REPLAY_NONCES: usize = 4096;
/// Maximum accepted byte length of a webhook nonce header (`B-08`).
const MAX_WEBHOOK_NONCE_LEN: usize = 256;
/// SHA-256 block size in bytes for RFC 2104 HMAC (`64` bytes).
const HMAC_SHA256_BLOCK_BYTES: usize = 64;
/// RFC 2104 inner padding byte (`0x36`).
const HMAC_IPAD_BYTE: u8 = 0x36;
/// RFC 2104 outer padding byte (`0x5c`).
const HMAC_OPAD_BYTE: u8 = 0x5c;

/// Computes the 32-byte RFC 2104 HMAC-SHA256 authentication tag over `message` using `secret`.
#[must_use]
pub fn compute_hmac_sha256_bytes(secret: &[u8], message: &[u8]) -> [u8; 32] {
    let mut key_block = [0u8; HMAC_SHA256_BLOCK_BYTES];
    if secret.len() > HMAC_SHA256_BLOCK_BYTES {
        let hashed = Sha256::digest(secret);
        key_block[..32].copy_from_slice(&hashed);
    } else if let Some(prefix) = key_block.get_mut(..secret.len()) {
        prefix.copy_from_slice(secret);
    }

    let mut ipad = [HMAC_IPAD_BYTE; HMAC_SHA256_BLOCK_BYTES];
    let mut opad = [HMAC_OPAD_BYTE; HMAC_SHA256_BLOCK_BYTES];
    for ((ip, op), &kb) in ipad.iter_mut().zip(opad.iter_mut()).zip(&key_block) {
        *ip ^= kb;
        *op ^= kb;
    }

    let mut inner = Sha256::new();
    inner.update(ipad);
    inner.update(message);
    let inner_hash = inner.finalize();

    let mut outer = Sha256::new();
    outer.update(opad);
    outer.update(inner_hash);
    let outer_hash = outer.finalize();

    let mut out = [0u8; 32];
    out.copy_from_slice(&outer_hash);
    out
}

/// Computes the lowercase hex-encoded RFC 2104 HMAC-SHA256 digest of `message` using `secret`.
#[must_use]
pub fn compute_hmac_sha256_hex(secret: &[u8], message: &[u8]) -> String {
    let tag = compute_hmac_sha256_bytes(secret, message);
    let mut hex = String::with_capacity(64);
    for b in tag {
        if write!(hex, "{b:02x}").is_err() {
            tracing::error!("unexpected error formatting HMAC hex byte");
        }
    }
    hex
}

/// Formats a GitHub/standard `sha256=<hex>` signature header value for `message` using `secret`.
#[must_use]
pub fn format_github_signature_256(secret: &[u8], message: &[u8]) -> String {
    format!("sha256={}", compute_hmac_sha256_hex(secret, message))
}

/// Returns the current Unix epoch timestamp in seconds.
#[must_use]
pub fn current_unix_timestamp_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

/// Computes the lowercase hex HMAC-SHA256 digest over `"{timestamp_secs}.{nonce}." || raw_body` (`B-08`).
#[must_use]
pub fn compute_timestamped_webhook_hmac_hex(
    secret: &[u8],
    timestamp_secs: u64,
    nonce: &str,
    raw_body: &[u8],
) -> String {
    let prefix = format!("{timestamp_secs}.{nonce}.");
    let mut msg = Vec::with_capacity(prefix.len() + raw_body.len());
    msg.extend_from_slice(prefix.as_bytes());
    msg.extend_from_slice(raw_body);
    compute_hmac_sha256_hex(secret, &msg)
}

/// Formats a `sha256=<hex>` signature over `"{timestamp_secs}.{nonce}." || raw_body` (`B-08`).
#[must_use]
pub fn format_timestamped_webhook_signature(
    secret: &[u8],
    timestamp_secs: u64,
    nonce: &str,
    raw_body: &[u8],
) -> String {
    format!(
        "sha256={}",
        compute_timestamped_webhook_hmac_hex(secret, timestamp_secs, nonce, raw_body)
    )
}

pub(crate) fn extract_webhook_timestamp_secs(headers: &HeaderMap) -> Option<u64> {
    let val = headers
        .get(HEADER_WEBHOOK_TIMESTAMP)
        .or_else(|| headers.get(HEADER_WEBHOOK_TIMESTAMP_ALT))?;
    let s = match val.to_str() {
        Ok(raw) => raw.trim(),
        Err(err) => {
            tracing::trace!(error = %err, "non-UTF8 webhook timestamp header");
            return None;
        }
    };
    if s.is_empty() {
        return None;
    }
    match s.parse::<u64>() {
        Ok(ts) => Some(ts),
        Err(err) => {
            tracing::trace!(error = %err, "invalid webhook timestamp integer");
            None
        }
    }
}

pub(crate) fn extract_webhook_nonce(headers: &HeaderMap) -> Option<&str> {
    let val = headers
        .get(HEADER_WEBHOOK_NONCE)
        .or_else(|| headers.get("x-github-delivery"))
        .or_else(|| headers.get("x-webhook-id"))?;
    let s = match val.to_str() {
        Ok(raw) => raw.trim(),
        Err(err) => {
            tracing::trace!(error = %err, "non-UTF8 webhook nonce header");
            return None;
        }
    };
    if s.is_empty()
        || s.len() > MAX_WEBHOOK_NONCE_LEN
        || s.contains('.')
        || s.bytes().any(|b| b <= 0x20 || b == 0x7f)
    {
        return None;
    }
    Some(s)
}

/// Bounded FIFO replay-protection cache rejecting duplicate `(scope, nonce)` deliveries within `300s` (`B-08`).
#[derive(Debug, Default)]
pub(crate) struct WebhookReplayCache {
    queue: VecDeque<(String, u64)>,
    seen: HashSet<String>,
}

impl WebhookReplayCache {
    pub(crate) fn check_and_insert(&mut self, scope: &str, nonce: &str, now_secs: u64) -> bool {
        while let Some((_, ts)) = self.queue.front() {
            if now_secs.saturating_sub(*ts) > WEBHOOK_TIMESTAMP_TOLERANCE_SECS {
                if let Some((expired_key, _)) = self.queue.pop_front() {
                    self.seen.remove(&expired_key);
                }
            } else {
                break;
            }
        }
        let key = format!("{scope}:{nonce}");
        if self.seen.contains(&key) {
            return false;
        }
        if self.queue.len() >= MAX_WEBHOOK_REPLAY_NONCES
            && let Some((evicted_key, _)) = self.queue.pop_front()
        {
            self.seen.remove(&evicted_key);
        }
        self.seen.insert(key.clone());
        self.queue.push_back((key, now_secs));
        true
    }

    pub(crate) fn clear(&mut self) {
        self.queue.clear();
        self.seen.clear();
    }
}

/// Verifies an inbound webhook request's cryptographic signature or Bearer token (`L138.B.1`, `B-08`).
///
/// Checks timestamp freshness (`<= 300s`), replay nonce, and constant-time MAC/Bearer equality
/// against `endpoint` and `resolved_secret` before JSON parsing.
#[must_use]
pub fn verify_webhook_request_auth(
    endpoint: &WebhookEndpointConfig,
    headers: &HeaderMap,
    raw_body: &[u8],
    resolved_secret: &str,
) -> bool {
    let secret_trimmed = resolved_secret.trim();
    if secret_trimmed.is_empty() {
        return false;
    }

    match endpoint.effective_auth_policy() {
        WebhookAuthPolicy::HmacSha256 {
            signature_header, ..
        } => {
            let Some(timestamp_secs) = extract_webhook_timestamp_secs(headers) else {
                return false;
            };
            let now_secs = current_unix_timestamp_secs();
            if now_secs.abs_diff(timestamp_secs) > WEBHOOK_TIMESTAMP_TOLERANCE_SECS {
                return false;
            }
            let Some(nonce) = extract_webhook_nonce(headers) else {
                return false;
            };
            let header_val = headers
                .get(signature_header.as_str())
                .or_else(|| headers.get(flm_config::DEFAULT_WEBHOOK_SIGNATURE_HEADER))
                .or_else(|| headers.get(flm_config::GITHUB_WEBHOOK_SIGNATURE_HEADER))
                .and_then(|v| match v.to_str() {
                    Ok(s) => Some(s),
                    Err(err) => {
                        tracing::debug!(error = %err, "invalid UTF-8 in webhook HMAC signature header");
                        None
                    }
                })
                .map(str::trim)
                .filter(|s| !s.is_empty());
            let Some(raw_sig) = header_val else {
                return false;
            };
            let normalized_sig = raw_sig
                .strip_prefix("sha256=")
                .or_else(|| raw_sig.strip_prefix("SHA256="))
                .unwrap_or(raw_sig)
                .trim()
                .to_ascii_lowercase();
            let expected_hex = compute_timestamped_webhook_hmac_hex(
                secret_trimmed.as_bytes(),
                timestamp_secs,
                nonce,
                raw_body,
            );
            constant_time_eq(expected_hex.as_bytes(), normalized_sig.as_bytes())
        }
        WebhookAuthPolicy::BearerToken { .. } => {
            if let Some(timestamp_secs) = extract_webhook_timestamp_secs(headers) {
                let now_secs = current_unix_timestamp_secs();
                if now_secs.abs_diff(timestamp_secs) > WEBHOOK_TIMESTAMP_TOLERANCE_SECS {
                    return false;
                }
            }
            let header_val = headers
                .get(AUTHORIZATION)
                .or_else(|| headers.get("x-flm-webhook-token"))
                .and_then(|v| match v.to_str() {
                    Ok(s) => Some(s),
                    Err(err) => {
                        tracing::debug!(error = %err, "invalid UTF-8 in webhook Bearer authorization header");
                        None
                    }
                })
                .map(str::trim)
                .filter(|s| !s.is_empty());
            let Some(raw_auth) = header_val else {
                return false;
            };
            let token = raw_auth
                .strip_prefix("Bearer ")
                .or_else(|| raw_auth.strip_prefix("bearer "))
                .unwrap_or(raw_auth)
                .trim();
            constant_time_eq(secret_trimmed.as_bytes(), token.as_bytes())
        }
    }
}

///Quarantined and pre-tainted webhook turn envelope produced by `POST /v1/flm/webhooks/{hook_id}` (`L138.B.1`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WebhookEventEnvelope {
    /// Webhook endpoint identifier (`hook_id`).
    pub hook_id: String,
    /// Target conversation identifier configured for this webhook.
    pub target_conversation_id: String,
    /// Raw payload wrapped in `<untrusted_tool_output source="webhook:{hook_id}">...</untrusted_tool_output>`.
    pub quarantined_payload: String,
    /// Parsed JSON payload.
    pub parsed_json: serde_json::Value,
    /// Provenance assigned to the webhook turn (`Provenance::Network { url: "webhook://{hook_id}" }`).
    pub provenance: Provenance,
    /// Pre-tainted turn taint tracker (`has_network_taint() == true`).
    pub turn_taint: TurnTaint,
    /// Lattice turn taint tier (`flm_agent::taint::TurnTaint::UntrustedNetwork`).
    pub lattice_taint: flm_agent::taint::TurnTaint,
    /// Optional explicit allowlist of tool names permitted on this webhook-triggered turn.
    pub allowed_tools_override: Option<Vec<String>>,
    /// Durable message ID if delivered into an [`AgentInbox`].
    pub inbox_message_id: Option<String>,
}

impl WebhookEventEnvelope {
    /// Checks whether `tool_name` is permitted to execute on the turn triggered by this webhook (`L138.B.1`).
    ///
    /// # Errors
    /// Returns [`ToolError::PermissionDenied`] when `tool_name` is a dangerous/mutating sink
    /// (`shell`, `terminal_exec`, `file_write`, `config_set`) not listed in `self.allowed_tools_override`.
    pub fn check_sink_allowed(&self, tool_name: &str) -> Result<(), ToolError> {
        self.turn_taint
            .check_sink_allowed(tool_name, self.allowed_tools_override.as_deref())?;
        self.lattice_taint
            .check_sink_allowed(tool_name, self.allowed_tools_override.as_deref())
    }
}

const SENDER_MODEL_WEBHOOK: &str = "webhook";

#[derive(Debug)]
struct WebhookEventLog {
    next_seq: u64,
    ring: VecDeque<(u64, WebhookEventEnvelope)>,
}

impl Default for WebhookEventLog {
    fn default() -> Self {
        Self {
            next_seq: 1,
            ring: VecDeque::new(),
        }
    }
}

/// Thread-safe registry and event log for inbound webhook endpoints (`L138.B.1`, `L174.D.1`, `B-08`).
#[derive(Debug, Default)]
pub struct WebhookHub {
    endpoints: RwLock<BTreeMap<String, WebhookEndpointConfig>>,
    secrets: RwLock<BTreeMap<String, String>>,
    inbox: RwLock<Option<AgentInbox>>,
    events: RwLock<WebhookEventLog>,
    replay_cache: Mutex<WebhookReplayCache>,
    notify: Arc<tokio::sync::Notify>,
}

impl WebhookHub {
    /// Creates a new empty [`WebhookHub`].
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Registers or updates a [`WebhookEndpointConfig`] under `hook_id`.
    pub fn register_endpoint(&self, hook_id: impl Into<String>, config: WebhookEndpointConfig) {
        let mut guard = match self.endpoints.write() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        };
        guard.insert(hook_id.into(), config);
    }

    /// Registers an in-memory secret value for `secret_key_name`.
    pub fn register_secret(
        &self,
        secret_key_name: impl Into<String>,
        secret_value: impl Into<String>,
    ) {
        let mut guard = match self.secrets.write() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        };
        guard.insert(secret_key_name.into(), secret_value.into());
    }

    /// Registers a [`WebhookEndpointConfig`] and its secret in one step.
    pub fn register_endpoint_with_secret(
        &self,
        hook_id: impl Into<String>,
        config: WebhookEndpointConfig,
        secret_value: impl Into<String>,
    ) {
        let key_name = match config.effective_auth_policy() {
            WebhookAuthPolicy::HmacSha256 {
                secret_key_name, ..
            }
            | WebhookAuthPolicy::BearerToken { secret_key_name } => secret_key_name,
        };
        if !key_name.is_empty() {
            self.register_secret(key_name, secret_value);
        }
        self.register_endpoint(hook_id, config);
    }

    /// Attaches an [`AgentInbox`] to receive quarantined webhook wakeup messages.
    pub fn attach_inbox(&self, inbox: AgentInbox) {
        let mut guard = match self.inbox.write() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        };
        *guard = Some(inbox);
    }

    /// Looks up the [`WebhookEndpointConfig`] for `hook_id`.
    #[must_use]
    pub fn endpoint(&self, hook_id: &str) -> Option<WebhookEndpointConfig> {
        let guard = match self.endpoints.read() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        };
        guard.get(hook_id).cloned()
    }

    /// Resolves the secret value for `secret_key_name` from in-memory secrets or environment / local secret files.
    #[must_use]
    pub fn resolve_secret(&self, secret_key_name: &str) -> Option<String> {
        let trimmed = secret_key_name.trim();
        if trimmed.is_empty() {
            return None;
        }
        {
            let guard = match self.secrets.read() {
                Ok(g) => g,
                Err(p) => p.into_inner(),
            };
            if let Some(val) = guard.get(trimmed) {
                return Some(val.clone());
            }
        }
        match std::env::var(trimmed) {
            Ok(env_val) if !env_val.is_empty() => return Some(env_val),
            Ok(_) => {}
            Err(err) => {
                tracing::trace!(key = %trimmed, error = %err, "webhook secret not present in process env");
            }
        }
        if let Some(resolved) = resolve_secret_from_env_or_local_files(trimmed)
            && !resolved.is_empty()
        {
            return Some(resolved);
        }
        None
    }

    /// Records a processed [`WebhookEventEnvelope`] and delivers it to the attached [`AgentInbox`] if present.
    pub fn record_and_deliver(
        &self,
        mut envelope: WebhookEventEnvelope,
        fallback_inbox: Option<&AgentInbox>,
    ) -> WebhookEventEnvelope {
        let now_ms =
            SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| {
                match u64::try_from(d.as_millis()).as_ref() {
                    Ok(&val) => val,
                    Err(_overflow) => u64::MAX,
                }
            });

        let inbox_opt = {
            let guard = match self.inbox.read() {
                Ok(g) => g,
                Err(p) => p.into_inner(),
            };
            guard.clone()
        };

        let target_inbox = inbox_opt.as_ref().or(fallback_inbox);
        if let Some(inbox) = target_inbox {
            let msg_id = inbox.deliver(
                envelope.target_conversation_id.clone(),
                AgentInboxMessage::PeerAgentMessage {
                    sender_id: format!("webhook:{}", envelope.hook_id),
                    sender_model_id: SENDER_MODEL_WEBHOOK.to_owned(),
                    mode: SteerMode::AfterCurrentTool,
                    interrupt: false,
                    content: envelope.quarantined_payload.clone(),
                },
                now_ms,
            );
            envelope.inbox_message_id = Some(msg_id);
        }

        {
            let mut events_guard = match self.events.write() {
                Ok(g) => g,
                Err(p) => p.into_inner(),
            };
            let seq = events_guard.next_seq;
            events_guard.next_seq = events_guard.next_seq.saturating_add(1);
            if events_guard.ring.len() >= MAX_RECORDED_WEBHOOK_EVENTS
                && let Some((evicted_seq, _)) = events_guard.ring.pop_front()
            {
                tracing::trace!(evicted_seq, "evicted oldest webhook event from ring");
            }
            events_guard.ring.push_back((seq, envelope.clone()));
        }
        self.notify.notify_waiters();
        envelope
    }

    /// Returns a handle to the [`tokio::sync::Notify`] signalled on every new webhook event.
    #[must_use]
    pub fn notifier(&self) -> Arc<tokio::sync::Notify> {
        Arc::clone(&self.notify)
    }

    /// Returns the latest monotonic sequence number assigned to a recorded webhook event (`0` when none).
    #[must_use]
    pub fn latest_seq(&self) -> u64 {
        let guard = match self.events.read() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        };
        guard.next_seq.saturating_sub(1)
    }

    /// Returns `(latest_seq, new_events)` for all retained events with monotonic sequence `> after_seq` (`L174.D.1`).
    ///
    /// Allocates `0` bytes and clones `0` envelopes when `latest_seq <= after_seq`.
    #[must_use]
    pub fn events_since(&self, after_seq: u64) -> (u64, Vec<WebhookEventEnvelope>) {
        let guard = match self.events.read() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        };
        let latest_seq = guard.next_seq.saturating_sub(1);
        if latest_seq <= after_seq || guard.ring.is_empty() {
            drop(guard);
            return (latest_seq, Vec::new());
        }
        let new_events = guard
            .ring
            .iter()
            .filter(|(seq, _)| *seq > after_seq)
            .map(|(_, env)| env.clone())
            .collect();
        drop(guard);
        (latest_seq, new_events)
    }

    /// Returns all currently retained [`WebhookEventEnvelope`]s (up to [`MAX_RECORDED_WEBHOOK_EVENTS`]).
    #[must_use]
    pub fn recorded_events(&self) -> Vec<WebhookEventEnvelope> {
        let guard = match self.events.read() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        };
        guard.ring.iter().map(|(_, env)| env.clone()).collect()
    }

    /// Clears all endpoints, secrets, replay cache entries, and recorded events from this hub.
    pub fn clear(&self) {
        match self.endpoints.write() {
            Ok(mut e) => e.clear(),
            Err(p) => p.into_inner().clear(),
        }
        match self.secrets.write() {
            Ok(mut s) => s.clear(),
            Err(p) => p.into_inner().clear(),
        }
        match self.events.write() {
            Ok(mut ev) => ev.ring.clear(),
            Err(p) => p.into_inner().ring.clear(),
        }
        match self.replay_cache.lock() {
            Ok(mut rc) => rc.clear(),
            Err(p) => p.into_inner().clear(),
        }
    }

    fn check_and_record_nonce(&self, hook_id: &str, nonce: &str, now_secs: u64) -> bool {
        let mut guard = match self.replay_cache.lock() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        };
        guard.check_and_insert(hook_id, nonce, now_secs)
    }
}

/// Builds a quarantined and pre-tainted [`WebhookEventEnvelope`] from a verified webhook payload (`L138.B.1`).
///
/// # Errors
/// Returns `StatusCode::BAD_REQUEST` (`400`) if `raw_body` is not valid UTF-8 or valid JSON.
pub fn build_quarantined_webhook_envelope(
    hook_id: &str,
    endpoint: &WebhookEndpointConfig,
    raw_body: &[u8],
) -> Result<WebhookEventEnvelope, StatusCode> {
    let raw_str = std::str::from_utf8(raw_body).map_err(|_err| StatusCode::BAD_REQUEST)?;
    let parsed_json: serde_json::Value =
        serde_json::from_str(raw_str).map_err(|_err| StatusCode::BAD_REQUEST)?;

    let source_tag = format!("webhook:{hook_id}");
    let quarantined_payload = quarantine_tool_output(&source_tag, raw_str);

    let provenance = Provenance::Network {
        url: format!("webhook://{hook_id}"),
    };
    let mut turn_taint = TurnTaint::new();
    turn_taint.record_untrusted("webhook", provenance.clone());

    let mut lattice_taint = flm_agent::taint::TurnTaint::Trusted;
    lattice_taint.record_untrusted("webhook", provenance.clone());

    Ok(WebhookEventEnvelope {
        hook_id: hook_id.to_owned(),
        target_conversation_id: endpoint.target_conversation_id.clone(),
        quarantined_payload,
        parsed_json,
        provenance,
        turn_taint,
        lattice_taint,
        allowed_tools_override: endpoint.allowed_tools_override.clone(),
        inbox_message_id: None,
    })
}

fn process_inbound_webhook(
    hub: &WebhookHub,
    app_state: Option<&AppState>,
    hook_id: &str,
    headers: &HeaderMap,
    raw_body: &[u8],
) -> Result<WebhookEventEnvelope, StatusCode> {
    let endpoint_from_hub = hub.endpoint(hook_id);
    let endpoint_from_app = app_state.and_then(|st| match &st.trajectory_store {
        TrajectoryStoreAttachment::Attached(app) => {
            app.config_snapshot().webhooks.get(hook_id).cloned()
        }
        TrajectoryStoreAttachment::NotAttached => None,
    });

    let Some(endpoint) = endpoint_from_hub.or(endpoint_from_app) else {
        return Err(StatusCode::NOT_FOUND);
    };
    if !endpoint.enabled {
        return Err(StatusCode::NOT_FOUND);
    }

    let secret_key_name = match endpoint.effective_auth_policy() {
        WebhookAuthPolicy::HmacSha256 {
            ref secret_key_name,
            ..
        }
        | WebhookAuthPolicy::BearerToken {
            ref secret_key_name,
        } => secret_key_name.clone(),
    };

    let Some(resolved_secret) = hub
        .resolve_secret(&secret_key_name)
        .filter(|s| !s.trim().is_empty())
    else {
        return Err(StatusCode::UNAUTHORIZED);
    };

    if !verify_webhook_request_auth(&endpoint, headers, raw_body, &resolved_secret) {
        return Err(StatusCode::UNAUTHORIZED);
    }

    let now_secs = current_unix_timestamp_secs();
    match endpoint.effective_auth_policy() {
        WebhookAuthPolicy::HmacSha256 { .. } => {
            let Some(nonce) = extract_webhook_nonce(headers) else {
                return Err(StatusCode::UNAUTHORIZED);
            };
            if !hub.check_and_record_nonce(hook_id, nonce, now_secs) {
                return Err(StatusCode::UNAUTHORIZED);
            }
        }
        WebhookAuthPolicy::BearerToken { .. } => {
            if let Some(nonce) = extract_webhook_nonce(headers)
                && !hub.check_and_record_nonce(hook_id, nonce, now_secs)
            {
                return Err(StatusCode::UNAUTHORIZED);
            }
        }
    }

    let envelope = build_quarantined_webhook_envelope(hook_id, &endpoint, raw_body)?;
    let fallback_inbox = app_state.and_then(|st| match &st.trajectory_store {
        TrajectoryStoreAttachment::Attached(app) => Some(app.inbox()),
        TrajectoryStoreAttachment::NotAttached => None,
    });

    Ok(hub.record_and_deliver(envelope, fallback_inbox))
}

const MSG_WEBHOOK_AUTH_FAILED: &str = "webhook authentication failed";
const MSG_WEBHOOK_NOT_FOUND: &str = "unknown or disabled webhook endpoint";
const MSG_WEBHOOK_INVALID_PAYLOAD: &str = "invalid webhook payload";

#[derive(Debug, Serialize)]
struct WebhookErrorDetail {
    code: u16,
    message: &'static str,
}

#[derive(Debug, Serialize)]
struct WebhookErrorEnvelope {
    error: WebhookErrorDetail,
}

fn webhook_error_response(status: StatusCode) -> Response {
    let message = match status {
        StatusCode::UNAUTHORIZED => MSG_WEBHOOK_AUTH_FAILED,
        StatusCode::NOT_FOUND => MSG_WEBHOOK_NOT_FOUND,
        _ => MSG_WEBHOOK_INVALID_PAYLOAD,
    };
    (
        status,
        Json(WebhookErrorEnvelope {
            error: WebhookErrorDetail {
                code: status.as_u16(),
                message,
            },
        }),
    )
        .into_response()
}

/// Axum handler for `POST /v1/flm/webhooks/{hook_id}` mounted on the primary server [`AppState`] (`L138.B.1`, `B-08`).
pub async fn handle_inbound_webhook(
    State(state): State<Arc<AppState>>,
    Path(hook_id): Path<String>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    match process_inbound_webhook(&state.webhook_hub, Some(&state), &hook_id, &headers, &body) {
        Ok(envelope) => (StatusCode::OK, Json(envelope)).into_response(),
        Err(status) => webhook_error_response(status),
    }
}

async fn handle_inbound_webhook_with_hub(
    State(hub): State<Arc<WebhookHub>>,
    Path(hook_id): Path<String>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    match process_inbound_webhook(&hub, None, &hook_id, &headers, &body) {
        Ok(envelope) => (StatusCode::OK, Json(envelope)).into_response(),
        Err(status) => webhook_error_response(status),
    }
}

/// Returns the [`Router<Arc<AppState>>`] mounting `POST /v1/flm/webhooks/{hook_id}` (`L138.B.1`).
pub fn webhook_routes() -> Router<Arc<AppState>> {
    Router::new().route(ROUTE_INBOUND_WEBHOOK, post(handle_inbound_webhook))
}

/// Returns a standalone [`Router`] backed by a dedicated [`WebhookHub`] (`L138.B.1`).
pub fn webhook_router_with_hub(hub: Arc<WebhookHub>) -> Router {
    Router::new()
        .route(ROUTE_INBOUND_WEBHOOK, post(handle_inbound_webhook_with_hub))
        .with_state(hub)
}
