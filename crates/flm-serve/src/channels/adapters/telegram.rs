//! Telegram Bot API polling adapter (`Track L138.F.1`).

#![forbid(unsafe_code)]

use std::sync::{
    Arc, Mutex,
    atomic::{AtomicI64, Ordering},
};

use flm_agent::{ApprovalGrantScope, ApprovalRequest, UserQuestionAnswer, UserQuestionRequested};
use flm_config::{ChannelConfig, TelegramChannelConfig, resolve_secret_from_env_or_local_files};
use serde::{Deserialize, Serialize};
use tokio::sync::oneshot;

use super::{
    ChannelAdapter, ChannelAdapterFuture, deserialize_opt_string_or_int, deserialize_string_or_int,
    http_json_request, serialize_channel_value, transport_err, try_serialize_channel_value,
};
use crate::channels::{
    CallbackResolution, ChannelApprovalBridge, ChannelDispatchError, ChannelInlineButton,
    ChannelKind, ChannelRouter, InboundChannelMessage, OutboundChannelCard, RoutedChannelTurn,
    current_unix_ms, lock_or_recover,
};

const CTX_TELEGRAM_SEND_MESSAGE: &str = "telegram_send_message_payload";
const TELEGRAM_PARSE_MODE_MARKDOWN: &str = "Markdown";
const TELEGRAM_CALLBACK_ACK_TEXT: &str = "Processed";
const TELEGRAM_METHOD_EDIT_MESSAGE_TEXT: &str = "editMessageText";
const TELEGRAM_METHOD_GET_UPDATES: &str = "getUpdates";
const TELEGRAM_METHOD_ANSWER_CALLBACK_QUERY: &str = "answerCallbackQuery";
const TELEGRAM_METHOD_SEND_MESSAGE: &str = "sendMessage";

#[derive(Debug, Serialize)]
struct TelegramInlineKeyboardButton<'a> {
    text: &'a str,
    callback_data: &'a str,
}

#[derive(Debug, Serialize)]
struct TelegramInlineKeyboardMarkup<'a> {
    inline_keyboard: [Vec<TelegramInlineKeyboardButton<'a>>; 1],
}

#[derive(Debug, Serialize)]
struct TelegramSendMessagePayload<'a> {
    chat_id: &'a str,
    text: &'a str,
    parse_mode: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    message_thread_id: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    reply_markup: Option<TelegramInlineKeyboardMarkup<'a>>,
}

#[derive(Debug, Serialize)]
struct TelegramEditMessageBody<'a> {
    chat_id: &'a str,
    message_id: i64,
    text: &'a str,
}

#[derive(Debug, Serialize)]
struct TelegramAnswerCallbackBody<'a> {
    callback_query_id: &'a str,
    text: &'static str,
}

#[derive(Debug, Serialize)]
struct TelegramLocalResultReceipt<T> {
    ok: bool,
    result: T,
}

/// Telegram user object inside a message or callback query (`L138.F.1`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TelegramUserDto {
    /// Telegram user ID (numeric or string).
    #[serde(deserialize_with = "deserialize_string_or_int")]
    pub id: String,
    /// Optional Telegram username.
    #[serde(default)]
    pub username: Option<String>,
}

/// Telegram chat object inside a message (`L138.F.1`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TelegramChatDto {
    /// Telegram chat ID (numeric or string).
    #[serde(deserialize_with = "deserialize_string_or_int")]
    pub id: String,
}

/// Telegram inbound message object (`L138.F.1`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TelegramMessageDto {
    /// Telegram message identifier within the chat.
    #[serde(default)]
    pub message_id: i64,
    /// Sender metadata.
    pub from: Option<TelegramUserDto>,
    /// Chat metadata.
    pub chat: TelegramChatDto,
    /// Optional forum topic / thread identifier.
    #[serde(default, deserialize_with = "deserialize_opt_string_or_int")]
    pub message_thread_id: Option<String>,
    /// Message text body.
    #[serde(default)]
    pub text: Option<String>,
    /// Unix timestamp in seconds.
    #[serde(default)]
    pub date: u64,
}

/// Telegram inline keyboard `callback_query` object (`L138.F.1`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TelegramCallbackQueryDto {
    /// Unique callback query identifier.
    #[serde(deserialize_with = "deserialize_string_or_int")]
    pub id: String,
    /// User who clicked the inline button.
    pub from: TelegramUserDto,
    /// Originating message, if present.
    #[serde(default)]
    pub message: Option<TelegramMessageDto>,
    /// Callback data payload.
    #[serde(default)]
    pub data: Option<String>,
}

/// Single update item returned by Telegram `getUpdates` (`L138.F.1`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TelegramUpdateDto {
    /// Monotonically increasing Telegram update ID.
    pub update_id: i64,
    /// Optional inbound chat message.
    #[serde(default)]
    pub message: Option<TelegramMessageDto>,
    /// Optional inline keyboard button press.
    #[serde(default)]
    pub callback_query: Option<TelegramCallbackQueryDto>,
}

/// Envelope returned by `GET /bot<token>/getUpdates` (`L138.F.1`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TelegramGetUpdatesResponse {
    /// Whether the Telegram API call succeeded.
    pub ok: bool,
    /// List of updates.
    #[serde(default)]
    pub result: Vec<TelegramUpdateDto>,
}

/// Summary of a single [`TelegramPollingAdapter::poll_once`] cycle (`L138.F.1`).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct TelegramPollSummary {
    /// Total updates fetched from `getUpdates`.
    pub updates_fetched: usize,
    /// Authorized inbound messages routed into conversations.
    pub routed_turns: Vec<RoutedChannelTurn>,
    /// Authorized inline button callbacks resolved via [`ChannelApprovalBridge`].
    pub resolved_callbacks: Vec<CallbackResolution>,
    /// Unauthorized sender IDs rejected at the boundary.
    pub rejected_senders: Vec<String>,
}

/// Official Telegram Bot API (`getUpdates` / `sendMessage` / `callback_query`) adapter (`L138.F.1`).
#[derive(Debug)]
pub struct TelegramPollingAdapter {
    config: TelegramChannelConfig,
    bot_token: String,
    router: Arc<ChannelRouter>,
    approval_bridge: Arc<ChannelApprovalBridge>,
    next_offset: AtomicI64,
    sent_cards: Mutex<Vec<OutboundChannelCard>>,
    edited_messages: Mutex<Vec<(String, i64, String)>>,
}

impl_adapter_common_methods!(TelegramPollingAdapter, TelegramChannelConfig);

impl TelegramPollingAdapter {
    /// Constructs a [`TelegramPollingAdapter`] from `config`, failing loud if `allowed_sender_ids` is empty (`L138.F.1`).
    ///
    /// # Errors
    /// Returns [`ChannelDispatchError::Config`] if `config.allowed_sender_ids` is empty.
    pub fn from_config(config: TelegramChannelConfig) -> Result<Self, ChannelDispatchError> {
        config.validate()?;
        let ch_cfg = ChannelConfig {
            telegram: TelegramChannelConfig {
                enabled: true,
                ..config.clone()
            },
            ..ChannelConfig::default()
        };
        let router = Arc::new(ChannelRouter::from_config(ch_cfg)?);
        let approval_bridge = Arc::new(ChannelApprovalBridge::new(
            ChannelKind::Telegram,
            config.allowed_sender_ids.clone(),
            "telegram_default_chat",
        )?);
        let bot_token = match resolve_secret_from_env_or_local_files(&config.bot_token_secret) {
            Some(s) => s.trim().to_owned(),
            None => String::new(),
        };
        Ok(Self {
            config,
            bot_token,
            router,
            approval_bridge,
            next_offset: AtomicI64::new(0),
            sent_cards: Mutex::new(Vec::new()),
            edited_messages: Mutex::new(Vec::new()),
        })
    }

    /// Overrides the Telegram bot token used for API requests.
    #[must_use]
    pub fn with_bot_token(mut self, token: impl Into<String>) -> Self {
        self.bot_token = token.into();
        self
    }

    /// Returns all `(chat_id, message_id, text)` message edits issued by this adapter.
    #[must_use]
    pub fn edited_messages(&self) -> Vec<(String, i64, String)> {
        lock_or_recover(&self.edited_messages).clone()
    }

    /// Formats an [`OutboundChannelCard`] into a Telegram `sendMessage` JSON payload with `reply_markup.inline_keyboard`.
    #[must_use]
    pub fn format_telegram_send_message_payload(card: &OutboundChannelCard) -> serde_json::Value {
        let reply_markup = (!card.buttons.is_empty()).then(|| {
            let row: Vec<TelegramInlineKeyboardButton<'_>> = card
                .buttons
                .iter()
                .map(|b: &ChannelInlineButton| TelegramInlineKeyboardButton {
                    text: &b.label,
                    callback_data: &b.callback_data,
                })
                .collect();
            TelegramInlineKeyboardMarkup {
                inline_keyboard: [row],
            }
        });
        serialize_channel_value(
            &TelegramSendMessagePayload {
                chat_id: &card.chat_id,
                text: &card.text,
                parse_mode: TELEGRAM_PARSE_MODE_MARKDOWN,
                message_thread_id: card.thread_id.as_deref(),
                reply_markup,
            },
            CTX_TELEGRAM_SEND_MESSAGE,
        )
    }

    fn endpoint_url(&self, method_name: &str) -> Result<Option<String>, ChannelDispatchError> {
        let Some(ref base) = self.config.api_base_url else {
            return Ok(None);
        };
        if self.bot_token.trim().is_empty() {
            return Err(ChannelDispatchError::Config(
                flm_config::ConfigError::InvalidValue {
                    key: "channels.telegram.bot_token_secret".to_owned(),
                    value: self.config.bot_token_secret.clone(),
                    expected: "resolvable non-empty bot token".to_owned(),
                },
            ));
        }
        Ok(Some(format!(
            "{}/bot{}/{}",
            base.trim_end_matches('/'),
            self.bot_token,
            method_name
        )))
    }

    /// Sends a debounced message edit (`POST /bot<token>/editMessageText`) for an in-flight stream.
    ///
    /// # Errors
    /// Returns [`ChannelDispatchError::Transport`] if the HTTP call fails.
    pub async fn edit_message_text(
        &self,
        chat_id: &str,
        message_id: i64,
        text: &str,
    ) -> Result<serde_json::Value, ChannelDispatchError> {
        lock_or_recover(&self.edited_messages).push((
            chat_id.to_owned(),
            message_id,
            text.to_owned(),
        ));
        let body = try_serialize_channel_value(
            ChannelKind::Telegram,
            &TelegramEditMessageBody {
                chat_id,
                message_id,
                text,
            },
        )?;
        if let Some(url) = self.endpoint_url(TELEGRAM_METHOD_EDIT_MESSAGE_TEXT)? {
            http_json_request(ChannelKind::Telegram, "POST", &url, Some(&body)).await
        } else {
            try_serialize_channel_value(
                ChannelKind::Telegram,
                &TelegramLocalResultReceipt {
                    ok: true,
                    result: &body,
                },
            )
        }
    }

    /// Polls `GET /bot<token>/getUpdates` once against `api_base_url`, routing authorized messages and button callbacks (`L138.F.1`).
    ///
    /// # Errors
    /// Returns [`ChannelDispatchError`] if the HTTP poll fails or returns invalid JSON.
    pub async fn poll_once(&self) -> Result<TelegramPollSummary, ChannelDispatchError> {
        self.validate()?;
        let offset = self.next_offset.load(Ordering::SeqCst);
        let base_url = self
            .endpoint_url(TELEGRAM_METHOD_GET_UPDATES)?
            .ok_or_else(|| {
                transport_err(
                    ChannelKind::Telegram,
                    "telegram api_base_url is not configured",
                )
            })?;
        let poll_url = format!(
            "{base_url}?offset={offset}&timeout={}",
            self.config.poll_timeout_secs
        );
        let raw_json = http_json_request(ChannelKind::Telegram, "GET", &poll_url, None).await?;
        let parsed: TelegramGetUpdatesResponse = serde_json::from_value(raw_json)
            .map_err(|e| transport_err(ChannelKind::Telegram, format!("invalid JSON: {e}")))?;

        let mut summary = TelegramPollSummary {
            updates_fetched: parsed.result.len(),
            ..TelegramPollSummary::default()
        };

        for update in &parsed.result {
            if update.update_id >= self.next_offset.load(Ordering::SeqCst) {
                self.next_offset
                    .store(update.update_id.saturating_add(1), Ordering::SeqCst);
            }
            if let Some(ref msg) = update.message {
                let inbound = InboundChannelMessage {
                    kind: ChannelKind::Telegram,
                    sender_id: msg.from.as_ref().map_or_else(String::new, |u| u.id.clone()),
                    external_chat_id: msg.chat.id.clone(),
                    external_thread_id: msg.message_thread_id.clone(),
                    text: msg.text.clone().unwrap_or_else(String::new),
                    attachments: Vec::new(),
                    timestamp_ms: if msg.date > 0 {
                        msg.date.saturating_mul(1000)
                    } else {
                        current_unix_ms()
                    },
                };
                match self.router.route_inbound_message(&inbound) {
                    Ok(turn) => summary.routed_turns.push(turn),
                    Err(ChannelDispatchError::UnauthorizedSender { sender_id: s, .. }) => {
                        summary.rejected_senders.push(s);
                    }
                    Err(err) => return Err(err),
                }
            }
            if let Some(ref cbq) = update.callback_query {
                let callback_data = cbq.data.as_deref().unwrap_or("");
                match self
                    .approval_bridge
                    .handle_button_callback(&cbq.from.id, callback_data)
                {
                    Ok(resolution) => {
                        if let Some(ack_url) =
                            self.endpoint_url(TELEGRAM_METHOD_ANSWER_CALLBACK_QUERY)?
                        {
                            let ack_body = try_serialize_channel_value(
                                ChannelKind::Telegram,
                                &TelegramAnswerCallbackBody {
                                    callback_query_id: &cbq.id,
                                    text: TELEGRAM_CALLBACK_ACK_TEXT,
                                },
                            )?;
                            if let Err(err) = http_json_request(
                                ChannelKind::Telegram,
                                "POST",
                                &ack_url,
                                Some(&ack_body),
                            )
                            .await
                            {
                                tracing::debug!(error = %err, "answerCallbackQuery failed");
                            }
                        }
                        summary.resolved_callbacks.push(resolution);
                    }
                    Err(ChannelDispatchError::UnauthorizedSender { sender_id: s, .. }) => {
                        summary.rejected_senders.push(s);
                    }
                    Err(err) => return Err(err),
                }
            }
        }
        Ok(summary)
    }
}

impl ChannelAdapter for TelegramPollingAdapter {
    fn kind(&self) -> ChannelKind {
        ChannelKind::Telegram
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
        Self::format_telegram_send_message_payload(card)
    }

    fn send_card<'a>(
        &'a self,
        card: &'a OutboundChannelCard,
    ) -> ChannelAdapterFuture<'a, serde_json::Value> {
        Box::pin(async move {
            self.validate()?;
            lock_or_recover(&self.sent_cards).push(card.clone());
            let payload = Self::format_telegram_send_message_payload(card);
            if let Some(url) = self.endpoint_url(TELEGRAM_METHOD_SEND_MESSAGE)? {
                http_json_request(ChannelKind::Telegram, "POST", &url, Some(&payload)).await
            } else {
                try_serialize_channel_value(
                    ChannelKind::Telegram,
                    &TelegramLocalResultReceipt {
                        ok: true,
                        result: &payload,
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
