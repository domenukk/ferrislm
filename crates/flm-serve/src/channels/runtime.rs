//! Serve-time webhook synchronization and messaging channel gateway runtime (`Track L138.G.1`).
//!
//! Implements `docs/design/personal_assistant_and_channels.md` §3.2 and §7.1–§7.2:
//! - [`sync_webhooks_from_config`] populates a [`WebhookHub`] from `FlmConfig.webhooks`.
//! - [`ChannelGatewayRuntime`] validates and constructs enabled [`TelegramPollingAdapter`],
//!   [`SlackSocketModeAdapter`], [`DiscordGatewayAdapter`], and [`GenericWebhookChannelAdapter`]
//!   instances from `FlmConfig.channels`, failing loud at startup when any enabled channel has
//!   an empty `allowed_sender_ids` allowlist.
//! - [`ChannelGatewayRuntime::dispatch_inbound_message`] and
//!   [`ChannelGatewayRuntime::execute_routed_channel_turn`] stream tokens from the live
//!   [`InferenceBackend`] through [`DebouncedChannelStreamEditor`] (`<= 1` edit per window)
//!   while enforcing `<untrusted_tool_output>` quarantine and `Provenance::Network` `TurnTaint`.
//! - [`ChannelGatewayRuntime::execute_queued_webhook_turn`] delivers quarantined webhook events
//!   into [`AgentInbox`] and drives [`InferenceBackend`] generation while preserving
//!   `WebhookEventEnvelope::check_sink_allowed` enforcement.

#![forbid(unsafe_code)]

use std::sync::Arc;

use flm_agent::{AgentInbox, AgentInboxMessage, ConversationId, SteerMode};
use flm_config::FlmConfig;
use serde::{Deserialize, Serialize};

use super::{
    ChannelApprovalBridge, ChannelDispatchError, ChannelKind, ChannelRouter,
    DebouncedChannelStreamEditor, DiscordGatewayAdapter, GenericWebhookChannelAdapter,
    InboundChannelMessage, OutboundChannelCard, RoutedChannelTurn, SlackSocketModeAdapter,
    TelegramPollingAdapter, current_unix_ms,
};
use crate::{
    InferenceBackend,
    api::webhooks::{WebhookEventEnvelope, WebhookHub},
};

/// Default fallback chat identifier for the shared [`ChannelApprovalBridge`].
const DEFAULT_GATEWAY_APPROVAL_CHAT_ID: &str = "default_channel_chat";
/// Internal placeholder allowlist entry used only when zero channels are enabled in `FlmConfig`,
/// allowing [`ChannelGatewayRuntime::from_flm_config`] to initialize in disabled state during `flm serve`.
const DISABLED_GATEWAY_PLACEHOLDER_SENDER_ID: &str = "__disabled_channel_gateway__";
/// Sender model identifier recorded on [`AgentInboxMessage::PeerAgentMessage`] for inbound webhooks.
const WEBHOOK_INBOX_SENDER_MODEL_ID: &str = "webhook";

/// Registers all `[webhooks.<hook_id>]` entries from `config.webhooks` into `hub` (`L138.G.1`).
///
/// Returns the number of registered webhook endpoints.
pub fn sync_webhooks_from_config(config: &FlmConfig, hub: &WebhookHub) -> usize {
    let mut registered_count = 0usize;
    for (hook_id, endpoint_cfg) in &config.webhooks {
        hub.register_endpoint(hook_id.clone(), endpoint_cfg.clone());
        registered_count += 1;
    }
    registered_count
}

/// Execution receipt returned after routing and streaming an inbound channel turn through
/// [`ChannelGatewayRuntime`] (`L138.G.1`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChannelTurnExecutionReceipt {
    /// Deterministic persistent [`ConversationId`] for `(kind, external_chat_id, external_thread_id)`.
    pub conversation_id: ConversationId,
    /// Messaging protocol kind (`Telegram`, `Slack`, `Discord`, `WebhookChat`).
    pub kind: ChannelKind,
    /// External chat, channel, or room identifier.
    pub external_chat_id: String,
    /// Optional external thread or topic identifier within the chat.
    pub external_thread_id: Option<String>,
    /// Final accumulated assistant response text.
    pub response_text: String,
    /// Number of debounced intermediate message edits emitted during token streaming.
    pub stream_edits_emitted: usize,
    /// Final outbound message card produced on stream completion.
    pub final_card: OutboundChannelCard,
}

/// Live messaging channel gateway runtime bridging [`ChannelRouter`], protocol adapters,
/// [`ChannelApprovalBridge`], and [`InferenceBackend`] (`L138.G.1`).
#[derive(Debug)]
pub struct ChannelGatewayRuntime {
    router: Arc<ChannelRouter>,
    approval_bridge: Arc<ChannelApprovalBridge>,
    backend: Arc<dyn InferenceBackend>,
    telegram: Option<Arc<TelegramPollingAdapter>>,
    slack: Option<Arc<SlackSocketModeAdapter>>,
    discord: Option<Arc<DiscordGatewayAdapter>>,
    webhook_chat: Option<Arc<GenericWebhookChannelAdapter>>,
}

impl ChannelGatewayRuntime {
    /// Constructs a [`ChannelGatewayRuntime`] from `config` and `backend` (`L138.G.1`).
    ///
    /// Calls [`ChannelRouter::from_config`] first so startup fails loud if any enabled channel
    /// has an empty or whitespace-only `allowed_sender_ids` allowlist. Constructs
    /// [`TelegramPollingAdapter`], [`SlackSocketModeAdapter`], [`DiscordGatewayAdapter`], and
    /// [`GenericWebhookChannelAdapter`] for each enabled channel, sharing a single
    /// [`ChannelRouter`] and [`ChannelApprovalBridge`].
    ///
    /// # Errors
    /// Returns [`ChannelDispatchError::Config`] if any enabled channel has an empty `allowed_sender_ids`.
    pub fn from_flm_config(
        config: &FlmConfig,
        backend: Arc<dyn InferenceBackend>,
    ) -> Result<Self, ChannelDispatchError> {
        let router = Arc::new(ChannelRouter::from_config(config.channels.clone())?);

        let mut combined_allowed_senders = Vec::new();
        let mut primary_kind = ChannelKind::Telegram;
        let mut found_primary = false;

        if config.channels.telegram.enabled {
            primary_kind = ChannelKind::Telegram;
            found_primary = true;
            combined_allowed_senders
                .extend(config.channels.telegram.allowed_sender_ids.iter().cloned());
        }
        if config.channels.slack.enabled {
            if !found_primary {
                primary_kind = ChannelKind::Slack;
                found_primary = true;
            }
            combined_allowed_senders
                .extend(config.channels.slack.allowed_sender_ids.iter().cloned());
        }
        if config.channels.discord.enabled {
            if !found_primary {
                primary_kind = ChannelKind::Discord;
                found_primary = true;
            }
            combined_allowed_senders
                .extend(config.channels.discord.allowed_sender_ids.iter().cloned());
        }
        if config.channels.webhook_chat.enabled {
            if !found_primary {
                primary_kind = ChannelKind::WebhookChat;
            }
            combined_allowed_senders.extend(
                config
                    .channels
                    .webhook_chat
                    .allowed_sender_ids
                    .iter()
                    .cloned(),
            );
        }

        if combined_allowed_senders.is_empty() {
            combined_allowed_senders.push(DISABLED_GATEWAY_PLACEHOLDER_SENDER_ID.to_owned());
        }

        let approval_bridge = Arc::new(ChannelApprovalBridge::new(
            primary_kind,
            combined_allowed_senders,
            DEFAULT_GATEWAY_APPROVAL_CHAT_ID,
        )?);

        let telegram = if config.channels.telegram.enabled {
            Some(Arc::new(
                TelegramPollingAdapter::from_config(config.channels.telegram.clone())?
                    .with_router(Arc::clone(&router))
                    .with_approval_bridge(Arc::clone(&approval_bridge)),
            ))
        } else {
            None
        };

        let slack = if config.channels.slack.enabled {
            Some(Arc::new(
                SlackSocketModeAdapter::from_config(config.channels.slack.clone())?
                    .with_router(Arc::clone(&router))
                    .with_approval_bridge(Arc::clone(&approval_bridge)),
            ))
        } else {
            None
        };

        let discord = if config.channels.discord.enabled {
            Some(Arc::new(
                DiscordGatewayAdapter::from_config(config.channels.discord.clone())?
                    .with_router(Arc::clone(&router))
                    .with_approval_bridge(Arc::clone(&approval_bridge)),
            ))
        } else {
            None
        };

        let webhook_chat = if config.channels.webhook_chat.enabled {
            Some(Arc::new(
                GenericWebhookChannelAdapter::from_config(config.channels.webhook_chat.clone())?
                    .with_router(Arc::clone(&router))
                    .with_approval_bridge(Arc::clone(&approval_bridge)),
            ))
        } else {
            None
        };

        Ok(Self {
            router,
            approval_bridge,
            backend,
            telegram,
            slack,
            discord,
            webhook_chat,
        })
    }

    /// Returns a reference to the shared [`ChannelRouter`].
    #[must_use]
    pub const fn router(&self) -> &Arc<ChannelRouter> {
        &self.router
    }

    /// Returns a reference to the shared [`ChannelApprovalBridge`].
    #[must_use]
    pub const fn approval_bridge(&self) -> &Arc<ChannelApprovalBridge> {
        &self.approval_bridge
    }

    /// Returns a reference to the underlying [`InferenceBackend`].
    #[must_use]
    pub const fn backend(&self) -> &Arc<dyn InferenceBackend> {
        &self.backend
    }

    /// Returns the constructed [`TelegramPollingAdapter`] when `[channels.telegram].enabled` is `true`.
    #[must_use]
    pub const fn telegram(&self) -> Option<&Arc<TelegramPollingAdapter>> {
        self.telegram.as_ref()
    }

    /// Overrides the Telegram bot token on the enabled [`TelegramPollingAdapter`].
    #[must_use]
    pub fn with_telegram_bot_token(mut self, token: impl Into<String>) -> Self {
        if let Some(existing) = self.telegram.take() {
            match Arc::try_unwrap(existing) {
                Ok(adapter) => {
                    self.telegram = Some(Arc::new(adapter.with_bot_token(token)));
                }
                Err(shared) => {
                    let mut cfg = shared.config().clone();
                    cfg.enabled = true;
                    match TelegramPollingAdapter::from_config(cfg) {
                        Ok(rebuilt) => {
                            self.telegram = Some(Arc::new(
                                rebuilt
                                    .with_router(Arc::clone(&self.router))
                                    .with_approval_bridge(Arc::clone(&self.approval_bridge))
                                    .with_bot_token(token),
                            ));
                        }
                        Err(err) => {
                            tracing::warn!(error = %err, "Failed rebuilding TelegramPollingAdapter for token override");
                            self.telegram = Some(shared);
                        }
                    }
                }
            }
        }
        self
    }

    /// Returns the constructed [`SlackSocketModeAdapter`] when `[channels.slack].enabled` is `true`.
    #[must_use]
    pub const fn slack(&self) -> Option<&Arc<SlackSocketModeAdapter>> {
        self.slack.as_ref()
    }

    /// Returns the constructed [`DiscordGatewayAdapter`] when `[channels.discord].enabled` is `true`.
    #[must_use]
    pub const fn discord(&self) -> Option<&Arc<DiscordGatewayAdapter>> {
        self.discord.as_ref()
    }

    /// Returns the constructed [`GenericWebhookChannelAdapter`] when `[channels.webhook_chat].enabled` is `true`.
    #[must_use]
    pub const fn webhook_chat(&self) -> Option<&Arc<GenericWebhookChannelAdapter>> {
        self.webhook_chat.as_ref()
    }

    /// Returns the count of enabled channel adapters (`0..=4`).
    #[must_use]
    pub const fn enabled_channel_count(&self) -> usize {
        (self.telegram.is_some() as usize)
            + (self.slack.is_some() as usize)
            + (self.discord.is_some() as usize)
            + (self.webhook_chat.is_some() as usize)
    }

    /// Routes `msg` via [`ChannelRouter::route_inbound_message`] and executes the resulting
    /// [`RoutedChannelTurn`] against [`InferenceBackend::generate_stream`] (`L138.G.1`).
    ///
    /// Unauthorized senders are rejected before touching [`InferenceBackend`] (`0` backend calls).
    ///
    /// # Errors
    /// Returns [`ChannelDispatchError::UnauthorizedSender`] if `msg.sender_id` is not in
    /// `allowed_sender_ids`, or [`ChannelDispatchError::Transport`] if backend generation fails.
    pub fn dispatch_inbound_message(
        &self,
        msg: InboundChannelMessage,
        max_tokens: usize,
    ) -> Result<ChannelTurnExecutionReceipt, ChannelDispatchError> {
        let routed_turn = self.router.route_inbound_message(&msg)?;
        drop(msg);
        self.execute_routed_channel_turn(&routed_turn, max_tokens)
    }

    /// Streams tokens from [`InferenceBackend::generate_stream`] for `turn` through a
    /// [`DebouncedChannelStreamEditor`] (`<= 1` edit per `edit_debounce_ms` window) (`L138.G.1`).
    ///
    /// # Errors
    /// Returns [`ChannelDispatchError::Transport`] if [`InferenceBackend::generate_stream`] returns an error.
    pub fn execute_routed_channel_turn(
        &self,
        turn: &RoutedChannelTurn,
        max_tokens: usize,
    ) -> Result<ChannelTurnExecutionReceipt, ChannelDispatchError> {
        let debounce_ms = match turn.conversation_key.kind {
            ChannelKind::Telegram => self.router.config().telegram.edit_debounce_ms,
            ChannelKind::Slack => self.router.config().slack.edit_debounce_ms,
            ChannelKind::Discord => self.router.config().discord.edit_debounce_ms,
            ChannelKind::WebhookChat => self.router.config().webhook_chat.edit_debounce_ms,
        }
        .max(1);

        let mut editor = DebouncedChannelStreamEditor::new(debounce_ms);
        let mut stream_edits_emitted = 0usize;

        let generated = self
            .backend
            .generate_stream(
                &turn.quarantined_text,
                None,
                Some(max_tokens),
                None,
                true,
                &mut |delta, _token_id| {
                    if editor.push_delta(delta).is_some() {
                        stream_edits_emitted += 1;
                    }
                    Ok(true)
                },
            )
            .map_err(|reason| ChannelDispatchError::Transport {
                channel: turn.conversation_key.kind,
                reason,
            })?;

        if editor.accumulated_text().is_empty()
            && !generated.is_empty()
            && editor.push_delta(&generated).is_some()
        {
            stream_edits_emitted += 1;
        }
        let response_text = editor.finalize();

        let final_card = OutboundChannelCard {
            chat_id: turn.conversation_key.external_chat_id.clone(),
            thread_id: turn.conversation_key.external_thread_id.clone(),
            text: response_text.clone(),
            buttons: Vec::new(),
        };

        Ok(ChannelTurnExecutionReceipt {
            conversation_id: turn.conversation_id.clone(),
            kind: turn.conversation_key.kind,
            external_chat_id: turn.conversation_key.external_chat_id.clone(),
            external_thread_id: turn.conversation_key.external_thread_id.clone(),
            response_text,
            stream_edits_emitted,
            final_card,
        })
    }

    /// Delivers a high-priority [`AgentInboxMessage`] for `envelope` into `inbox` and drives
    /// [`InferenceBackend::generate_stream`] on `&envelope.quarantined_payload` while preserving
    /// [`WebhookEventEnvelope::check_sink_allowed`] enforcement (`L138.G.1`).
    ///
    /// # Errors
    /// Returns `Err(String)` if [`InferenceBackend::generate_stream`] fails.
    pub fn execute_queued_webhook_turn(
        &self,
        envelope: &WebhookEventEnvelope,
        inbox: &AgentInbox,
        max_tokens: usize,
    ) -> Result<String, String> {
        let msg_id = inbox.deliver(
            envelope.target_conversation_id.clone(),
            AgentInboxMessage::PeerAgentMessage {
                sender_id: format!("webhook:{}", envelope.hook_id),
                sender_model_id: WEBHOOK_INBOX_SENDER_MODEL_ID.to_owned(),
                mode: SteerMode::Interrupt,
                interrupt: true,
                content: envelope.quarantined_payload.clone(),
            },
            current_unix_ms(),
        );
        tracing::trace!(%msg_id, "delivered webhook turn into agent inbox");

        let mut streamed_text = String::new();
        let generated = self.backend.generate_stream(
            &envelope.quarantined_payload,
            None,
            Some(max_tokens),
            None,
            true,
            &mut |delta, _token_id| {
                streamed_text.push_str(delta);
                Ok(true)
            },
        )?;

        if streamed_text.is_empty() {
            Ok(generated)
        } else {
            Ok(streamed_text)
        }
    }
}
