//! Generic JSON webhook chat adapter (Matrix, Mattermost, Google Chat) (`Track L138.F.1`).

#![forbid(unsafe_code)]

use std::sync::{Arc, Mutex};

use flm_agent::{ApprovalGrantScope, ApprovalRequest, UserQuestionAnswer, UserQuestionRequested};
use flm_config::{
    ChannelConfig, GenericWebhookChannelConfig, resolve_secret_from_env_or_local_files,
};
use serde::Serialize;
use tokio::sync::oneshot;

use super::{
    ChannelAdapter, ChannelAdapterFuture, http_json_request, json_opt_string, json_str,
    serialize_channel_value, try_serialize_channel_value,
};
use crate::{
    api::webhooks::{
        WEBHOOK_TIMESTAMP_TOLERANCE_SECS, WebhookReplayCache, compute_hmac_sha256_hex,
        compute_timestamped_webhook_hmac_hex, current_unix_timestamp_secs,
    },
    auth_keys::constant_time_eq,
    channels::{
        CallbackResolution, ChannelApprovalBridge, ChannelDispatchError, ChannelInlineButton,
        ChannelKind, ChannelRouter, InboundChannelMessage, OutboundChannelCard, RoutedChannelTurn,
        current_unix_ms, lock_or_recover,
    },
};

const CTX_WEBHOOK_CARD_PAYLOAD: &str = "webhook_card_payload";

#[derive(Debug, Serialize)]
struct WebhookCardPayload<'a> {
    chat_id: &'a str,
    thread_id: &'a Option<String>,
    text: &'a str,
    buttons: &'a [ChannelInlineButton],
}

#[derive(Debug, Serialize)]
struct WebhookLocalSendReceipt<'a> {
    ok: bool,
    card: &'a serde_json::Value,
}

/// Outcome of processing an inbound generic webhook chat event (`L138.F.1`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum WebhookChatInboundOutcome {
    /// Routed a chat message into a persistent conversation.
    MessageRouted(RoutedChannelTurn),
    /// Resolved an inline approval/choice button callback or `/approve <id>` / `/deny <id>` command.
    CallbackResolved(CallbackResolution),
}

/// Generic JSON webhook chat adapter (Matrix, Mattermost, Google Chat) (`L138.F.1`, `B-08`).
#[derive(Debug)]
pub struct GenericWebhookChannelAdapter {
    config: GenericWebhookChannelConfig,
    secret_value: Option<String>,
    router: Arc<ChannelRouter>,
    approval_bridge: Arc<ChannelApprovalBridge>,
    sent_cards: Mutex<Vec<OutboundChannelCard>>,
    replay_cache: Mutex<WebhookReplayCache>,
}

impl_adapter_common_methods!(GenericWebhookChannelAdapter, GenericWebhookChannelConfig);

impl GenericWebhookChannelAdapter {
    /// Constructs a [`GenericWebhookChannelAdapter`] from `config`, failing loud if `allowed_sender_ids` is empty (`L138.F.1`).
    ///
    /// # Errors
    /// Returns [`ChannelDispatchError::Config`] if `config.allowed_sender_ids` is empty.
    pub fn from_config(config: GenericWebhookChannelConfig) -> Result<Self, ChannelDispatchError> {
        config.validate()?;
        let ch_cfg = ChannelConfig {
            webhook_chat: GenericWebhookChannelConfig {
                enabled: true,
                ..config.clone()
            },
            ..ChannelConfig::default()
        };
        let router = Arc::new(ChannelRouter::from_config(ch_cfg)?);
        let approval_bridge = Arc::new(ChannelApprovalBridge::new(
            ChannelKind::WebhookChat,
            config.allowed_sender_ids.clone(),
            "webhook_default_chat",
        )?);
        let secret_value = resolve_secret_from_env_or_local_files(&config.secret_key_name)
            .map(|s| s.trim().to_owned())
            .filter(|s| !s.is_empty());
        Ok(Self {
            config,
            secret_value,
            router,
            approval_bridge,
            sent_cards: Mutex::new(Vec::new()),
            replay_cache: Mutex::new(WebhookReplayCache::default()),
        })
    }

    /// Configures an explicit HMAC-SHA256 secret for verifying inbound webhook chat payloads.
    #[must_use]
    pub fn with_secret(mut self, secret: impl Into<String>) -> Self {
        let trimmed = secret.into().trim().to_owned();
        self.secret_value = (!trimmed.is_empty()).then_some(trimmed);
        self
    }

    /// Verifies a raw HMAC-SHA256 signature header against `raw_body` in constant time,
    /// failing closed when the adapter secret is unresolved or empty (`B-08`).
    #[must_use]
    pub fn verify_signature(&self, signature_header_value: &str, raw_body: &[u8]) -> bool {
        let Some(ref secret) = self.secret_value else {
            return false;
        };
        let secret_trimmed = secret.trim();
        if secret_trimmed.is_empty() {
            return false;
        }
        let normalized = signature_header_value
            .trim()
            .strip_prefix("sha256=")
            .or_else(|| signature_header_value.trim().strip_prefix("SHA256="))
            .unwrap_or_else(|| signature_header_value.trim())
            .to_ascii_lowercase();
        let expected = compute_hmac_sha256_hex(secret_trimmed.as_bytes(), raw_body);
        constant_time_eq(expected.as_bytes(), normalized.as_bytes())
    }

    /// Formats an [`OutboundChannelCard`] into a generic JSON webhook payload.
    #[must_use]
    pub fn format_webhook_card_payload(card: &OutboundChannelCard) -> serde_json::Value {
        serialize_channel_value(
            &WebhookCardPayload {
                chat_id: &card.chat_id,
                thread_id: &card.thread_id,
                text: &card.text,
                buttons: &card.buttons,
            },
            CTX_WEBHOOK_CARD_PAYLOAD,
        )
    }

    /// Verifies an inbound webhook chat payload with a required secret, signed timestamp within
    /// `300s`, and bounded per-adapter nonce replay cache (`B-08`).
    ///
    /// # Errors
    /// Returns [`ChannelDispatchError::UnauthorizedSender`] if the secret is unresolved, the
    /// timestamp is missing/stale (`> 300s`), the nonce is missing/replayed, or the HMAC fails.
    pub fn handle_signed_inbound_request(
        &self,
        signature_header_value: Option<&str>,
        timestamp_header_value: Option<&str>,
        nonce_header_value: Option<&str>,
        raw_body: &[u8],
    ) -> Result<WebhookChatInboundOutcome, ChannelDispatchError> {
        let Some(secret) = self
            .secret_value
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        else {
            return Err(ChannelDispatchError::UnauthorizedSender {
                channel: ChannelKind::WebhookChat,
                sender_id: "<unresolved-webhook-secret>".to_owned(),
            });
        };
        let Some(sig_raw) = signature_header_value
            .map(str::trim)
            .filter(|s| !s.is_empty())
        else {
            return Err(ChannelDispatchError::UnauthorizedSender {
                channel: ChannelKind::WebhookChat,
                sender_id: "<missing-webhook-signature>".to_owned(),
            });
        };
        let Some(ts_secs) =
            timestamp_header_value
                .map(str::trim)
                .and_then(|s| match s.parse::<u64>() {
                    Ok(ts) => Some(ts),
                    Err(err) => {
                        tracing::trace!(error = %err, "invalid webhook timestamp integer");
                        None
                    }
                })
        else {
            return Err(ChannelDispatchError::UnauthorizedSender {
                channel: ChannelKind::WebhookChat,
                sender_id: "<missing-or-invalid-webhook-timestamp>".to_owned(),
            });
        };
        let now_secs = current_unix_timestamp_secs();
        if now_secs.abs_diff(ts_secs) > WEBHOOK_TIMESTAMP_TOLERANCE_SECS {
            return Err(ChannelDispatchError::UnauthorizedSender {
                channel: ChannelKind::WebhookChat,
                sender_id: "<stale-webhook-timestamp>".to_owned(),
            });
        }
        let Some(nonce) = nonce_header_value.map(str::trim).filter(|s| {
            !s.is_empty()
                && s.len() <= 256
                && !s.contains('.')
                && !s.bytes().any(|b| b <= 0x20 || b == 0x7f)
        }) else {
            return Err(ChannelDispatchError::UnauthorizedSender {
                channel: ChannelKind::WebhookChat,
                sender_id: "<missing-or-invalid-webhook-nonce>".to_owned(),
            });
        };

        let normalized_sig = sig_raw
            .strip_prefix("sha256=")
            .or_else(|| sig_raw.strip_prefix("SHA256="))
            .or_else(|| sig_raw.strip_prefix("v1="))
            .unwrap_or(sig_raw)
            .trim()
            .to_ascii_lowercase();
        let expected_hex =
            compute_timestamped_webhook_hmac_hex(secret.as_bytes(), ts_secs, nonce, raw_body);
        if !constant_time_eq(expected_hex.as_bytes(), normalized_sig.as_bytes()) {
            return Err(ChannelDispatchError::UnauthorizedSender {
                channel: ChannelKind::WebhookChat,
                sender_id: "<invalid-webhook-signature>".to_owned(),
            });
        }

        if !lock_or_recover(&self.replay_cache).check_and_insert("webhook_chat", nonce, now_secs) {
            return Err(ChannelDispatchError::UnauthorizedSender {
                channel: ChannelKind::WebhookChat,
                sender_id: "<replayed-webhook-nonce>".to_owned(),
            });
        }

        let parsed: serde_json::Value =
            serde_json::from_slice(raw_body).map_err(|err| ChannelDispatchError::Transport {
                channel: ChannelKind::WebhookChat,
                reason: format!("invalid webhook JSON body: {err}"),
            })?;
        self.handle_inbound_json(&parsed)
    }

    /// Verifies a composite signed header (`"t=<unix_secs>,n=<nonce>,sha256=<hex>"`) and dispatches
    /// the parsed JSON payload, failing closed when the secret is unresolved or timestamp/nonce is missing (`B-08`).
    ///
    /// # Errors
    /// Returns [`ChannelDispatchError::UnauthorizedSender`] if secret, timestamp (`<= 300s`), nonce,
    /// or HMAC verification fails, or [`ChannelDispatchError::Transport`] on malformed JSON.
    pub fn handle_signed_inbound_bytes(
        &self,
        signature_header_value: Option<&str>,
        raw_body: &[u8],
    ) -> Result<WebhookChatInboundOutcome, ChannelDispatchError> {
        let mut ts_part: Option<&str> = None;
        let mut nonce_part: Option<&str> = None;
        let mut sig_part: Option<&str> = None;
        if let Some(raw_hdr) = signature_header_value {
            for kv in raw_hdr.split(',') {
                let trimmed = kv.trim();
                if let Some(v) = trimmed.strip_prefix("t=") {
                    ts_part = Some(v.trim());
                } else if let Some(v) = trimmed.strip_prefix("n=") {
                    nonce_part = Some(v.trim());
                } else if trimmed.starts_with("sha256=")
                    || trimmed.starts_with("SHA256=")
                    || trimmed.starts_with("v1=")
                {
                    sig_part = Some(trimmed);
                }
            }
        }
        self.handle_signed_inbound_request(sig_part, ts_part, nonce_part, raw_body)
    }

    /// Processes an inbound generic webhook JSON payload (either a chat message or a button callback).
    ///
    /// # Errors
    /// Returns [`ChannelDispatchError::UnauthorizedSender`] if `sender_id` is not in `allowed_sender_ids`.
    pub fn handle_inbound_json(
        &self,
        payload: &serde_json::Value,
    ) -> Result<WebhookChatInboundOutcome, ChannelDispatchError> {
        let sender_id = {
            let s = json_str(payload, "sender_id");
            if s.is_empty() {
                json_str(payload, "user_id")
            } else {
                s
            }
        };

        let cb_data = json_str(payload, "callback_data").trim();
        if !cb_data.is_empty() {
            let res = self
                .approval_bridge
                .handle_button_callback(sender_id, cb_data)?;
            return Ok(WebhookChatInboundOutcome::CallbackResolved(res));
        }

        let text = json_str(payload, "text");
        let trimmed_text = text.trim();
        if trimmed_text.starts_with("/approve ") || trimmed_text.starts_with("/deny ") {
            let res = self
                .approval_bridge
                .handle_button_callback(sender_id, trimmed_text)?;
            return Ok(WebhookChatInboundOutcome::CallbackResolved(res));
        }

        let chat_id = {
            let c = json_str(payload, "chat_id");
            if c.is_empty() {
                let ch = json_str(payload, "channel_id");
                if ch.is_empty() {
                    "webhook_default_chat"
                } else {
                    ch
                }
            } else {
                c
            }
        };

        let msg = InboundChannelMessage {
            kind: ChannelKind::WebhookChat,
            sender_id: sender_id.to_owned(),
            external_chat_id: chat_id.to_owned(),
            external_thread_id: json_opt_string(payload, "thread_id"),
            text: text.to_owned(),
            attachments: Vec::new(),
            timestamp_ms: current_unix_ms(),
        };
        let routed = self.router.route_inbound_message(&msg)?;
        Ok(WebhookChatInboundOutcome::MessageRouted(routed))
    }
}

impl ChannelAdapter for GenericWebhookChannelAdapter {
    fn kind(&self) -> ChannelKind {
        ChannelKind::WebhookChat
    }

    fn validate(&self) -> Result<(), ChannelDispatchError> {
        self.config.validate()?;
        Ok(())
    }

    fn is_sender_allowed(&self, sender_id: &str) -> bool {
        self.config.is_sender_allowed(sender_id)
    }

    fn edit_debounce_ms(&self) -> u64 {
        self.config.edit_debounce_ms
    }

    fn format_outbound_card_payload(&self, card: &OutboundChannelCard) -> serde_json::Value {
        Self::format_webhook_card_payload(card)
    }

    fn send_card<'a>(
        &'a self,
        card: &'a OutboundChannelCard,
    ) -> ChannelAdapterFuture<'a, serde_json::Value> {
        Box::pin(async move {
            self.validate()?;
            lock_or_recover(&self.sent_cards).push(card.clone());
            let payload = Self::format_webhook_card_payload(card);
            if let Some(ref url) = self.config.outbound_url {
                http_json_request(ChannelKind::WebhookChat, "POST", url, Some(&payload)).await
            } else {
                try_serialize_channel_value(
                    ChannelKind::WebhookChat,
                    &WebhookLocalSendReceipt {
                        ok: true,
                        card: &payload,
                    },
                )
            }
        })
    }

    fn handle_button_callback(
        &self,
        sender_id: &str,
        callback_data: &str,
    ) -> Result<CallbackResolution, ChannelDispatchError> {
        self.approval_bridge
            .handle_button_callback(sender_id, callback_data)
    }
}
