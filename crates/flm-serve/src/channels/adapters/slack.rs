//! Slack Socket Mode and Events API adapter (`Track L138.F.1`).

#![forbid(unsafe_code)]

use std::sync::{Arc, Mutex};

use flm_agent::{ApprovalGrantScope, ApprovalRequest, UserQuestionAnswer, UserQuestionRequested};
use flm_config::{ChannelConfig, SlackChannelConfig};
use serde::Serialize;
use tokio::sync::oneshot;

use super::{
    ChannelAdapter, ChannelAdapterFuture, json_opt_string, json_str, serialize_channel_value,
    try_serialize_channel_value,
};
use crate::channels::{
    CallbackResolution, ChannelApprovalBridge, ChannelDispatchError, ChannelKind, ChannelRouter,
    InboundChannelMessage, OutboundChannelCard, RoutedChannelTurn, current_unix_ms,
    lock_or_recover,
};

const CTX_SLACK_BLOCK_KIT_PAYLOAD: &str = "slack_block_kit_payload";
const SLACK_TEXT_TYPE_MRKDWN: &str = "mrkdwn";
const SLACK_TEXT_TYPE_PLAIN: &str = "plain_text";
const SLACK_ELEMENT_TYPE_BUTTON: &str = "button";

#[derive(Debug, Serialize)]
struct SlackTextObject<'a> {
    #[serde(rename = "type")]
    text_type: &'static str,
    text: &'a str,
}

#[derive(Debug, Serialize)]
struct SlackButtonElement<'a> {
    #[serde(rename = "type")]
    element_type: &'static str,
    text: SlackTextObject<'a>,
    action_id: &'a str,
    value: &'a str,
}

#[derive(Debug, Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum SlackBlock<'a> {
    Section {
        text: SlackTextObject<'a>,
    },
    Actions {
        elements: Vec<SlackButtonElement<'a>>,
    },
}

#[derive(Debug, Serialize)]
struct SlackPostMessagePayload<'a> {
    channel: &'a str,
    text: &'a str,
    blocks: Vec<SlackBlock<'a>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    thread_ts: Option<&'a str>,
}

#[derive(Debug, Serialize)]
struct SlackLocalSendReceipt<'a> {
    ok: bool,
    message: &'a serde_json::Value,
}

/// Outcome of processing a Slack Socket Mode envelope (`L138.F.1`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SlackEnvelopeOutcome {
    /// Routed an inbound Slack message event.
    MessageRouted(RoutedChannelTurn),
    /// Resolved a Slack Block Kit interactive button action.
    ButtonResolved(CallbackResolution),
}

/// Official Slack Socket Mode / Events API adapter (`L138.F.1`).
#[derive(Debug)]
pub struct SlackSocketModeAdapter {
    config: SlackChannelConfig,
    router: Arc<ChannelRouter>,
    approval_bridge: Arc<ChannelApprovalBridge>,
    sent_cards: Mutex<Vec<OutboundChannelCard>>,
}

impl_adapter_common_methods!(SlackSocketModeAdapter, SlackChannelConfig);

impl SlackSocketModeAdapter {
    /// Constructs a [`SlackSocketModeAdapter`] from `config`, failing loud if `allowed_sender_ids` is empty (`L138.F.1`).
    ///
    /// # Errors
    /// Returns [`ChannelDispatchError::Config`] if `config.allowed_sender_ids` is empty.
    pub fn from_config(config: SlackChannelConfig) -> Result<Self, ChannelDispatchError> {
        config.validate()?;
        let ch_cfg = ChannelConfig {
            slack: SlackChannelConfig {
                enabled: true,
                ..config.clone()
            },
            ..ChannelConfig::default()
        };
        let router = Arc::new(ChannelRouter::from_config(ch_cfg)?);
        let approval_bridge = Arc::new(ChannelApprovalBridge::new(
            ChannelKind::Slack,
            config.allowed_sender_ids.clone(),
            "slack_default_channel",
        )?);
        Ok(Self {
            config,
            router,
            approval_bridge,
            sent_cards: Mutex::new(Vec::new()),
        })
    }

    /// Formats an [`OutboundChannelCard`] into a Slack Block Kit `chat.postMessage` JSON payload (`L138.F.1`).
    #[must_use]
    pub fn format_slack_block_kit_payload(card: &OutboundChannelCard) -> serde_json::Value {
        let mut blocks = vec![SlackBlock::Section {
            text: SlackTextObject {
                text_type: SLACK_TEXT_TYPE_MRKDWN,
                text: &card.text,
            },
        }];
        if !card.buttons.is_empty() {
            let elements: Vec<SlackButtonElement<'_>> = card
                .buttons
                .iter()
                .map(|b| SlackButtonElement {
                    element_type: SLACK_ELEMENT_TYPE_BUTTON,
                    text: SlackTextObject {
                        text_type: SLACK_TEXT_TYPE_PLAIN,
                        text: &b.label,
                    },
                    action_id: &b.callback_data,
                    value: &b.callback_data,
                })
                .collect();
            blocks.push(SlackBlock::Actions { elements });
        }
        serialize_channel_value(
            &SlackPostMessagePayload {
                channel: &card.chat_id,
                text: &card.text,
                blocks,
                thread_ts: card.thread_id.as_deref(),
            },
            CTX_SLACK_BLOCK_KIT_PAYLOAD,
        )
    }

    /// Processes a Slack Socket Mode JSON envelope (`events_api` or `interactive` `block_actions`).
    ///
    /// # Errors
    /// Returns [`ChannelDispatchError`] if the sender is unauthorized or the payload is invalid.
    pub fn handle_socket_mode_envelope(
        &self,
        envelope: &serde_json::Value,
    ) -> Result<SlackEnvelopeOutcome, ChannelDispatchError> {
        let env_type = envelope
            .get("type")
            .and_then(serde_json::Value::as_str)
            .unwrap_or("events_api");
        let payload = envelope.get("payload").unwrap_or(envelope);

        if env_type == "interactive" || payload.get("actions").is_some() {
            let sender_id = payload.get("user").map_or("", |u| json_str(u, "id"));
            let callback_data = payload
                .get("actions")
                .and_then(serde_json::Value::as_array)
                .and_then(|arr| arr.first())
                .map_or("", |act| {
                    let val = json_str(act, "value");
                    if val.is_empty() {
                        json_str(act, "action_id")
                    } else {
                        val
                    }
                });
            let resolved = self
                .approval_bridge
                .handle_button_callback(sender_id, callback_data)?;
            return Ok(SlackEnvelopeOutcome::ButtonResolved(resolved));
        }

        let event = payload.get("event").unwrap_or(payload);
        let msg = InboundChannelMessage {
            kind: ChannelKind::Slack,
            sender_id: json_str(event, "user").to_owned(),
            external_chat_id: json_str(event, "channel").to_owned(),
            external_thread_id: json_opt_string(event, "thread_ts"),
            text: json_str(event, "text").to_owned(),
            attachments: Vec::new(),
            timestamp_ms: current_unix_ms(),
        };
        let routed = self.router.route_inbound_message(&msg)?;
        Ok(SlackEnvelopeOutcome::MessageRouted(routed))
    }
}

impl ChannelAdapter for SlackSocketModeAdapter {
    fn kind(&self) -> ChannelKind {
        ChannelKind::Slack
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
        Self::format_slack_block_kit_payload(card)
    }

    fn send_card<'a>(
        &'a self,
        card: &'a OutboundChannelCard,
    ) -> ChannelAdapterFuture<'a, serde_json::Value> {
        Box::pin(async move {
            self.validate()?;
            let chat_lower = card.chat_id.trim().to_ascii_lowercase();
            if chat_lower.starts_with("http://") || chat_lower.starts_with("https://") {
                return Err(ChannelDispatchError::Config(
                    flm_config::ConfigError::InvalidValue {
                        key: "channels.slack.chat_id".to_owned(),
                        value: card.chat_id.clone(),
                        expected: "Slack channel identifier, never an HTTP(S) URL".to_owned(),
                    },
                ));
            }
            lock_or_recover(&self.sent_cards).push(card.clone());
            let app_tok_lower = self.config.app_token_secret.trim().to_ascii_lowercase();
            let endpoint_url = (app_tok_lower.starts_with("http://")
                || app_tok_lower.starts_with("https://"))
            .then_some(self.config.app_token_secret.as_str());
            if let Some(url) = endpoint_url {
                let token = (!self.config.bot_token_secret.trim().is_empty())
                    .then_some(self.config.bot_token_secret.as_str());
                return self.post_chat_message(url, token, card).await;
            }
            let payload = Self::format_slack_block_kit_payload(card);
            try_serialize_channel_value(
                ChannelKind::Slack,
                &SlackLocalSendReceipt {
                    ok: true,
                    message: &payload,
                },
            )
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
