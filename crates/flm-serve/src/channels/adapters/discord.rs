//! Discord Gateway and Interactions adapter (`Track L138.F.1`).

#![forbid(unsafe_code)]

use std::sync::{Arc, Mutex};

use flm_agent::{ApprovalGrantScope, ApprovalRequest, UserQuestionAnswer, UserQuestionRequested};
use flm_config::{ChannelConfig, DiscordChannelConfig};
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

const CTX_DISCORD_COMPONENTS_PAYLOAD: &str = "discord_components_payload";
const CALLBACK_PREFIX_DENY: &str = "deny:";
const CALLBACK_PREFIX_APPROVE: &str = "approve";

#[derive(Debug, Serialize)]
struct DiscordButtonComponent<'a> {
    #[serde(rename = "type")]
    component_type: u8,
    style: u8,
    label: &'a str,
    custom_id: &'a str,
}

#[derive(Debug, Serialize)]
struct DiscordActionRow<'a> {
    #[serde(rename = "type")]
    component_type: u8,
    components: Vec<DiscordButtonComponent<'a>>,
}

#[derive(Debug, Serialize)]
struct DiscordComponentsPayload<'a> {
    channel_id: &'a str,
    thread_id: &'a Option<String>,
    content: &'a str,
    components: Vec<DiscordActionRow<'a>>,
}

#[derive(Debug, Serialize)]
struct DiscordLocalSendReceipt<'a> {
    ok: bool,
    message: &'a serde_json::Value,
}

/// Discord component type for Action Row (`1`).
pub const DISCORD_COMPONENT_TYPE_ACTION_ROW: u8 = 1;
/// Discord component type for interactive Button (`2`).
pub const DISCORD_COMPONENT_TYPE_BUTTON: u8 = 2;
/// Discord button style for Primary (`1`).
pub const DISCORD_BUTTON_STYLE_PRIMARY: u8 = 1;
/// Discord button style for Success (`3`).
pub const DISCORD_BUTTON_STYLE_SUCCESS: u8 = 3;
/// Discord button style for Danger (`4`).
pub const DISCORD_BUTTON_STYLE_DANGER: u8 = 4;

/// Outcome of processing a Discord Gateway dispatch event (`L138.F.1`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DiscordDispatchOutcome {
    /// Routed a Discord `MESSAGE_CREATE` event.
    MessageRouted(RoutedChannelTurn),
    /// Resolved a Discord `INTERACTION_CREATE` message component button click.
    InteractionResolved(CallbackResolution),
}

/// Official Discord Gateway WebSocket + Interactions adapter (`L138.F.1`).
#[derive(Debug)]
pub struct DiscordGatewayAdapter {
    config: DiscordChannelConfig,
    router: Arc<ChannelRouter>,
    approval_bridge: Arc<ChannelApprovalBridge>,
    sent_cards: Mutex<Vec<OutboundChannelCard>>,
}

impl_adapter_common_methods!(DiscordGatewayAdapter, DiscordChannelConfig);

impl DiscordGatewayAdapter {
    /// Constructs a [`DiscordGatewayAdapter`] from `config`, failing loud if `allowed_sender_ids` is empty (`L138.F.1`).
    ///
    /// # Errors
    /// Returns [`ChannelDispatchError::Config`] if `config.allowed_sender_ids` is empty.
    pub fn from_config(config: DiscordChannelConfig) -> Result<Self, ChannelDispatchError> {
        config.validate()?;
        let ch_cfg = ChannelConfig {
            discord: DiscordChannelConfig {
                enabled: true,
                ..config.clone()
            },
            ..ChannelConfig::default()
        };
        let router = Arc::new(ChannelRouter::from_config(ch_cfg)?);
        let approval_bridge = Arc::new(ChannelApprovalBridge::new(
            ChannelKind::Discord,
            config.allowed_sender_ids.clone(),
            "discord_default_channel",
        )?);
        Ok(Self {
            config,
            router,
            approval_bridge,
            sent_cards: Mutex::new(Vec::new()),
        })
    }

    /// Formats an [`OutboundChannelCard`] into a Discord message payload with Action Row (`type: 1`) and Button (`type: 2`) components (`L138.F.1`).
    #[must_use]
    pub fn format_discord_components_payload(card: &OutboundChannelCard) -> serde_json::Value {
        let components = if card.buttons.is_empty() {
            Vec::new()
        } else {
            let buttons: Vec<DiscordButtonComponent<'_>> = card
                .buttons
                .iter()
                .map(|b| {
                    let style = if b.callback_data.starts_with(CALLBACK_PREFIX_DENY) {
                        DISCORD_BUTTON_STYLE_DANGER
                    } else if b.callback_data.starts_with(CALLBACK_PREFIX_APPROVE) {
                        DISCORD_BUTTON_STYLE_SUCCESS
                    } else {
                        DISCORD_BUTTON_STYLE_PRIMARY
                    };
                    DiscordButtonComponent {
                        component_type: DISCORD_COMPONENT_TYPE_BUTTON,
                        style,
                        label: &b.label,
                        custom_id: &b.callback_data,
                    }
                })
                .collect();
            vec![DiscordActionRow {
                component_type: DISCORD_COMPONENT_TYPE_ACTION_ROW,
                components: buttons,
            }]
        };
        serialize_channel_value(
            &DiscordComponentsPayload {
                channel_id: &card.chat_id,
                thread_id: &card.thread_id,
                content: &card.text,
                components,
            },
            CTX_DISCORD_COMPONENTS_PAYLOAD,
        )
    }

    /// Processes a Discord Gateway `MESSAGE_CREATE` or `INTERACTION_CREATE` event (`L138.F.1`).
    ///
    /// # Errors
    /// Returns [`ChannelDispatchError`] if the user snowflake is unauthorized or the payload is invalid.
    pub fn handle_gateway_dispatch(
        &self,
        event_type: &str,
        data: &serde_json::Value,
    ) -> Result<DiscordDispatchOutcome, ChannelDispatchError> {
        if event_type.eq_ignore_ascii_case("INTERACTION_CREATE") {
            let sender_id = data
                .get("member")
                .and_then(|m| m.get("user"))
                .or_else(|| data.get("user"))
                .map_or("", |u| json_str(u, "id"));
            let custom_id = data.get("data").map_or("", |d| json_str(d, "custom_id"));
            let resolved = self
                .approval_bridge
                .handle_button_callback(sender_id, custom_id)?;
            return Ok(DiscordDispatchOutcome::InteractionResolved(resolved));
        }

        let msg = InboundChannelMessage {
            kind: ChannelKind::Discord,
            sender_id: data
                .get("author")
                .map_or("", |a| json_str(a, "id"))
                .to_owned(),
            external_chat_id: json_str(data, "channel_id").to_owned(),
            external_thread_id: data.get("thread").and_then(|t| json_opt_string(t, "id")),
            text: json_str(data, "content").to_owned(),
            attachments: Vec::new(),
            timestamp_ms: current_unix_ms(),
        };
        let routed = self.router.route_inbound_message(&msg)?;
        Ok(DiscordDispatchOutcome::MessageRouted(routed))
    }
}

impl ChannelAdapter for DiscordGatewayAdapter {
    fn kind(&self) -> ChannelKind {
        ChannelKind::Discord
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
        Self::format_discord_components_payload(card)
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
                        key: "channels.discord.chat_id".to_owned(),
                        value: card.chat_id.clone(),
                        expected: "Discord channel identifier, never an HTTP(S) URL".to_owned(),
                    },
                ));
            }
            lock_or_recover(&self.sent_cards).push(card.clone());
            let endpoint_url = match self.config.application_id.as_deref() {
                Some(app_id) => {
                    let lower = app_id.trim().to_ascii_lowercase();
                    if lower.starts_with("http://") || lower.starts_with("https://") {
                        Some(app_id)
                    } else {
                        None
                    }
                }
                None => None,
            };
            if let Some(url) = endpoint_url {
                let token = (!self.config.bot_token_secret.trim().is_empty())
                    .then_some(self.config.bot_token_secret.as_str());
                return self.post_channel_message(url, token, card).await;
            }
            let payload = Self::format_discord_components_payload(card);
            try_serialize_channel_value(
                ChannelKind::Discord,
                &DiscordLocalSendReceipt {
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
