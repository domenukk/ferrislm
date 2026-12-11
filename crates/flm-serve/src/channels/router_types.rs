//! Core channel protocol identifiers, conversation keys, turn envelopes, and callback actions (`L138.F.1`, `L174.D.1`).

#![forbid(unsafe_code)]

use std::{
    fmt::{self, Write as _},
    str::FromStr,
};

use flm_agent::{
    ApprovalGrantScope, ConversationId, Permission, Provenance, ToolError, TurnTaint,
    UserQuestionAnswer,
};
use flm_config::SessionExecutionMode;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

/// Canonical wire identifier for the Telegram Bot API channel (`"telegram"`).
pub const CHANNEL_KIND_TELEGRAM_STR: &str = "telegram";
/// Canonical wire identifier for the Slack Socket Mode / Events API channel (`"slack"`).
pub const CHANNEL_KIND_SLACK_STR: &str = "slack";
/// Canonical wire identifier for the Discord Gateway / Interactions channel (`"discord"`).
pub const CHANNEL_KIND_DISCORD_STR: &str = "discord";
/// Canonical wire identifier for the generic JSON webhook chat channel (`"webhook_chat"`).
pub const CHANNEL_KIND_WEBHOOK_CHAT_STR: &str = "webhook_chat";
const CHANNEL_KIND_WEBHOOK_SHORT_STR: &str = "webhook";

/// Callback data prefix for single-execution approval (`"approve_once:"`).
pub const CALLBACK_PREFIX_APPROVE_ONCE: &str = "approve_once:";
/// Shorthand callback data prefix for single-execution approval (`"approve:"`).
pub const CALLBACK_PREFIX_APPROVE_SHORT: &str = "approve:";
/// Callback data prefix for session-scoped approval (`"approve_session:"`).
pub const CALLBACK_PREFIX_APPROVE_SESSION: &str = "approve_session:";
/// Callback data prefix for denying an approval request (`"deny:"`).
pub const CALLBACK_PREFIX_DENY: &str = "deny:";
const CALLBACK_PREFIX_DENY_ONCE: &str = "deny_once:";
/// Callback data prefix for answering a multiple-choice question (`"choice:"`).
pub const CALLBACK_PREFIX_CHOICE: &str = "choice:";
const SLASH_CMD_APPROVE_PREFIX: &str = "/approve ";
const SLASH_CMD_DENY_PREFIX: &str = "/deny ";

/// Button label for single-execution approval (`"Approve Once"`).
pub const BUTTON_LABEL_APPROVE_ONCE: &str = "Approve Once";
/// Button label for session-scoped approval (`"Approve Session"`).
pub const BUTTON_LABEL_APPROVE_SESSION: &str = "Approve Session";
/// Button label for denying a request (`"Deny"`).
pub const BUTTON_LABEL_DENY: &str = "Deny";

/// Maximum number of recent [`RoutedChannelTurn`]s retained in a [`super::ChannelRouter`] ring buffer.
pub const MAX_RECORDED_ROUTED_TURNS: usize = 256;

const CONVERSATION_ID_DIGEST_BYTES: usize = 6;
const MAX_CONVERSATION_SEGMENT_LEN: usize = 32;
const ANONYMOUS_SEGMENT: &str = "anon";
const CONFIG_KEY_CHANNEL_KIND: &str = "channels.kind";
const CONFIG_EXPECTED_CHANNEL_KIND: &str =
    "one of 'telegram', 'slack', 'discord', or 'webhook_chat'";

/// Supported official messaging bot gateway protocols (`docs/design/personal_assistant_and_channels.md` §7.1).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ChannelKind {
    /// Telegram Bot API (`getUpdates` long-polling or webhook + `sendMessage`).
    Telegram,
    /// Slack Socket Mode (outbound WebSocket) or Events API.
    Slack,
    /// Discord Gateway WebSocket + REST `/interactions`.
    Discord,
    /// Generic inbound/outbound JSON webhook (Matrix, Mattermost, Google Chat).
    WebhookChat,
}

impl ChannelKind {
    /// All supported official [`ChannelKind`] variants.
    pub const ALL: [Self; 4] = [
        Self::Telegram,
        Self::Slack,
        Self::Discord,
        Self::WebhookChat,
    ];

    /// Returns the canonical `snake_case` identifier (`"telegram"`, `"slack"`, `"discord"`, `"webhook_chat"`).
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Telegram => CHANNEL_KIND_TELEGRAM_STR,
            Self::Slack => CHANNEL_KIND_SLACK_STR,
            Self::Discord => CHANNEL_KIND_DISCORD_STR,
            Self::WebhookChat => CHANNEL_KIND_WEBHOOK_CHAT_STR,
        }
    }
}

impl fmt::Display for ChannelKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for ChannelKind {
    type Err = ChannelDispatchError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            CHANNEL_KIND_TELEGRAM_STR => Ok(Self::Telegram),
            CHANNEL_KIND_SLACK_STR => Ok(Self::Slack),
            CHANNEL_KIND_DISCORD_STR => Ok(Self::Discord),
            CHANNEL_KIND_WEBHOOK_CHAT_STR | CHANNEL_KIND_WEBHOOK_SHORT_STR => Ok(Self::WebhookChat),
            _ => Err(ChannelDispatchError::Config(
                flm_config::ConfigError::InvalidValue {
                    key: CONFIG_KEY_CHANNEL_KIND.to_owned(),
                    value: s.to_owned(),
                    expected: CONFIG_EXPECTED_CHANNEL_KIND.to_owned(),
                },
            )),
        }
    }
}

/// Errors produced by the messaging channel router, adapters, and approval button bridge (`L138.F.1`).
#[derive(Debug, thiserror::Error, Clone, PartialEq, Eq)]
pub enum ChannelDispatchError {
    /// Configuration validation failed (such as an empty `allowed_sender_ids` on an enabled channel).
    #[error("channel configuration error: {0}")]
    Config(#[from] flm_config::ConfigError),
    /// Sender ID is not listed in the channel's `allowed_sender_ids` allowlist.
    #[error("unauthorized sender '{sender_id}' on channel '{channel}': not in allowed_sender_ids")]
    UnauthorizedSender {
        /// Channel on which the message or button callback arrived.
        channel: ChannelKind,
        /// Rejected external sender identifier.
        sender_id: String,
    },
    /// Target channel is disabled in `ChannelConfig`.
    #[error("channel '{0}' is disabled")]
    ChannelDisabled(ChannelKind),
    /// Button callback data could not be parsed (`approve_once:<id>`, `approve_session:<id>`, `deny:<id>`, `choice:<id>:<idx>`).
    #[error("invalid channel button callback payload '{0}'")]
    InvalidCallbackData(String),
    /// Referenced approval request ID or question ID is not pending or was already resolved.
    #[error("unknown or already-resolved channel approval/question request id '{0}'")]
    UnknownRequestId(String),
    /// Selected choice index is out of bounds for the pending question.
    #[error(
        "choice index {index} out of bounds for question '{request_id}' (available options: {option_count})"
    )]
    ChoiceIndexOutOfBounds {
        /// Question identifier.
        request_id: String,
        /// Requested 0-based option index.
        index: usize,
        /// Total number of options on the question.
        option_count: usize,
    },
    /// Transport or protocol error communicating with the external chat service.
    #[error("channel transport error on '{channel}': {reason}")]
    Transport {
        /// Channel kind.
        channel: ChannelKind,
        /// Error detail message.
        reason: String,
    },
}

fn sanitize_id_segment(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len().min(MAX_CONVERSATION_SEGMENT_LEN));
    for ch in raw.trim().chars().take(MAX_CONVERSATION_SEGMENT_LEN) {
        if ch.is_ascii_alphanumeric() || matches!(ch, '_' | '-' | '.') {
            out.push(ch);
        } else {
            out.push('_');
        }
    }
    if out.is_empty() {
        ANONYMOUS_SEGMENT.to_owned()
    } else {
        out
    }
}

/// Composite key identifying an external messaging chat and optional thread (`L138.F.1`).
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct ChannelConversationKey {
    /// Messaging protocol kind (`Telegram`, `Slack`, `Discord`, `WebhookChat`).
    pub kind: ChannelKind,
    /// External chat, channel, or room identifier.
    pub external_chat_id: String,
    /// Optional external thread or topic identifier within the chat.
    pub external_thread_id: Option<String>,
}

impl ChannelConversationKey {
    /// Creates a new [`ChannelConversationKey`], normalizing blank thread IDs to `None`.
    #[must_use]
    pub fn new(
        kind: ChannelKind,
        external_chat_id: impl Into<String>,
        external_thread_id: Option<String>,
    ) -> Self {
        let normalized_thread = external_thread_id
            .map(|t| t.trim().to_owned())
            .filter(|t| !t.is_empty());
        Self {
            kind,
            external_chat_id: external_chat_id.into().trim().to_owned(),
            external_thread_id: normalized_thread,
        }
    }

    /// Maps `(self.kind, self.external_chat_id, self.external_thread_id)` deterministically to a
    /// persistent [`ConversationId`] (`docs/design/personal_assistant_and_channels.md` §7.2).
    #[must_use]
    pub fn deterministic_conversation_id(&self) -> ConversationId {
        let safe_chat = sanitize_id_segment(&self.external_chat_id);
        let mut hasher = Sha256::new();
        hasher.update(self.kind.as_str().as_bytes());
        hasher.update(b"\0");
        hasher.update(self.external_chat_id.as_bytes());
        hasher.update(b"\0");
        if let Some(ref thread) = self.external_thread_id {
            hasher.update(b"thread:");
            hasher.update(thread.as_bytes());
        } else {
            hasher.update(b"root");
        }
        let digest = hasher.finalize();
        let mut short_hex = String::with_capacity(CONVERSATION_ID_DIGEST_BYTES * 2);
        for &byte in digest.iter().take(CONVERSATION_ID_DIGEST_BYTES) {
            if write!(short_hex, "{byte:02x}").is_err() {
                tracing::error!("unexpected error formatting conversation id digest");
            }
        }
        let raw_id = match &self.external_thread_id {
            Some(thread) => format!(
                "channel:{}:{}:{}:{}",
                self.kind.as_str(),
                safe_chat,
                sanitize_id_segment(thread),
                short_hex
            ),
            None => format!("channel:{}:{}:{}", self.kind.as_str(), safe_chat, short_hex),
        };
        ConversationId::new(raw_id)
    }
}

/// Inbound message received from an external messaging channel (`L138.F.1`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct InboundChannelMessage {
    /// Source channel protocol (`Telegram`, `Slack`, `Discord`, `WebhookChat`).
    pub kind: ChannelKind,
    /// External sender/user ID (checked against `allowed_sender_ids`).
    pub sender_id: String,
    /// External chat/channel ID.
    pub external_chat_id: String,
    /// Optional thread/topic ID within the chat.
    pub external_thread_id: Option<String>,
    /// Raw message text from the external chat user.
    pub text: String,
    /// Optional attachment URIs or file identifiers.
    #[serde(default)]
    pub attachments: Vec<String>,
    /// Message timestamp in Unix milliseconds.
    pub timestamp_ms: u64,
}

/// Quarantined and pre-tainted turn envelope produced by [`super::ChannelRouter::route_inbound_message`] (`L138.F.1`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RoutedChannelTurn {
    /// Normalized `(kind, external_chat_id, external_thread_id)` key.
    pub conversation_key: ChannelConversationKey,
    /// Deterministic persistent [`ConversationId`].
    pub conversation_id: ConversationId,
    /// Verified sender ID from `allowed_sender_ids`.
    pub sender_id: String,
    /// Message text wrapped in `<untrusted_tool_output source="channel:<kind>:<sender_id>">...</untrusted_tool_output>`.
    pub quarantined_text: String,
    /// Assigned [`Provenance::Network`] origin.
    pub provenance: Provenance,
    /// Pre-tainted turn taint tracker (`has_network_taint() == true`).
    pub turn_taint: TurnTaint,
    /// Pre-tainted 5-tier join-semilattice taint (`flm_agent::taint::TurnTaint::UntrustedNetwork`).
    pub lattice_taint: flm_agent::taint::TurnTaint,
    /// Default execution mode configured for this channel.
    pub execution_mode: SessionExecutionMode,
    /// Durable message ID if delivered into an attached [`flm_agent::AgentInbox`].
    pub inbox_message_id: Option<String>,
}

impl RoutedChannelTurn {
    /// Checks whether `tool_name` is permitted to execute on this channel-triggered turn (`L138.F.1`).
    ///
    /// # Errors
    /// Returns [`ToolError::PermissionDenied`] when `tool_name` is a dangerous/mutating sink
    /// (`shell`, `terminal_exec`, `file_write`, `config_set`) blocked by [`TurnTaint`].
    pub fn check_sink_allowed(&self, tool_name: &str) -> Result<(), ToolError> {
        self.turn_taint.check_sink_allowed(tool_name, None)
    }

    /// Returns `true` if `(tool_name, permission)` is permitted in headless execution without human approval.
    #[must_use]
    pub fn is_headless_tool_allowed(&self, tool_name: &str, permission: Permission) -> bool {
        self.lattice_taint
            .is_headless_tool_call_allowed(tool_name, permission)
    }
}

/// Interactive inline button attached to an [`OutboundChannelCard`] (`L138.F.1`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChannelInlineButton {
    /// Human-readable button label (`"Approve Once"`, `"Approve Session"`, `"Deny"`, or option label).
    pub label: String,
    /// Structured callback payload (`"approve_once:<id>"`, `"approve_session:<id>"`, `"deny:<id>"`, `"choice:<id>:<idx>"`).
    pub callback_data: String,
}

/// Outbound message or interactive card with inline buttons sent to a messaging channel (`L138.F.1`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OutboundChannelCard {
    /// Target external chat/channel ID.
    pub chat_id: String,
    /// Optional target thread/topic ID within the chat.
    pub thread_id: Option<String>,
    /// Formatted Markdown/text body of the message or prompt card.
    pub text: String,
    /// Interactive inline action buttons (`[Approve Once]`, `[Approve Session]`, `[Deny]`, or question options).
    #[serde(default)]
    pub buttons: Vec<ChannelInlineButton>,
}

/// Parsed action from an interactive inline button callback (`L138.F.1`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum ChannelCallbackAction {
    /// Single-execution approval (`approve_once:<request_id>` or `approve:<request_id>`).
    ApproveOnce {
        /// Target [`flm_agent::ApprovalRequest::id`].
        request_id: String,
    },
    /// Session-scoped approval (`approve_session:<request_id>`).
    ApproveSession {
        /// Target [`flm_agent::ApprovalRequest::id`].
        request_id: String,
    },
    /// Denial (`deny:<request_id>`).
    Deny {
        /// Target [`flm_agent::ApprovalRequest::id`].
        request_id: String,
    },
    /// Question option selection (`choice:<request_id>:<index>`).
    Choice {
        /// Target [`flm_agent::UserQuestionRequested::question_id`].
        request_id: String,
        /// 0-based index into `UserQuestionRequested::options`.
        index: usize,
    },
}

impl ChannelCallbackAction {
    /// Parses a button `callback_data` string (or `/approve <id>` / `/deny <id>` command reply).
    ///
    /// # Errors
    /// Returns [`ChannelDispatchError::InvalidCallbackData`] if `raw` does not match a known pattern.
    pub fn parse(raw: &str) -> Result<Self, ChannelDispatchError> {
        let trimmed = raw.trim();
        let invalid = || ChannelDispatchError::InvalidCallbackData(raw.to_owned());
        if let Some(rest) = trimmed
            .strip_prefix(CALLBACK_PREFIX_APPROVE_ONCE)
            .or_else(|| trimmed.strip_prefix(CALLBACK_PREFIX_APPROVE_SHORT))
            .or_else(|| trimmed.strip_prefix(SLASH_CMD_APPROVE_PREFIX))
        {
            let id = rest.trim();
            return (!id.is_empty())
                .then(|| Self::ApproveOnce {
                    request_id: id.to_owned(),
                })
                .ok_or_else(invalid);
        }
        if let Some(rest) = trimmed.strip_prefix(CALLBACK_PREFIX_APPROVE_SESSION) {
            let id = rest.trim();
            return (!id.is_empty())
                .then(|| Self::ApproveSession {
                    request_id: id.to_owned(),
                })
                .ok_or_else(invalid);
        }
        if let Some(rest) = trimmed
            .strip_prefix(CALLBACK_PREFIX_DENY)
            .or_else(|| trimmed.strip_prefix(CALLBACK_PREFIX_DENY_ONCE))
            .or_else(|| trimmed.strip_prefix(SLASH_CMD_DENY_PREFIX))
        {
            let id = rest.trim();
            return (!id.is_empty())
                .then(|| Self::Deny {
                    request_id: id.to_owned(),
                })
                .ok_or_else(invalid);
        }
        if let Some(rest) = trimmed.strip_prefix(CALLBACK_PREFIX_CHOICE) {
            let (req_id, idx_raw) = rest.rsplit_once(':').ok_or_else(invalid)?;
            let id = req_id.trim();
            if id.is_empty() {
                return Err(invalid());
            }
            let index = idx_raw.trim().parse::<usize>().map_err(|err| {
                tracing::debug!(error = %err, raw = %idx_raw, "invalid choice index in callback data");
                invalid()
            })?;
            return Ok(Self::Choice {
                request_id: id.to_owned(),
                index,
            });
        }
        Err(invalid())
    }
}

/// Outcome returned when [`super::ChannelApprovalBridge::handle_button_callback`] resolves a pending request (`L138.F.1`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum CallbackResolution {
    /// A pending [`flm_agent::PermissionBroker`] [`flm_agent::ApprovalRequest`] was resolved with `granted_scope`.
    ApprovalResolved {
        /// Resolved [`flm_agent::ApprovalRequest::id`].
        request_id: String,
        /// Granted scope (`AllowOnce`, `AllowForSession`, or `DenyOnce`).
        granted_scope: ApprovalGrantScope,
        /// Authorized sender ID who clicked the button.
        approved_by: String,
    },
    /// A pending `AskQuestionTool` [`flm_agent::UserQuestionRequested`] was answered with option `selected_index`.
    QuestionAnswered {
        /// Resolved [`flm_agent::UserQuestionRequested::question_id`].
        request_id: String,
        /// 0-based index of the chosen option.
        selected_index: usize,
        /// Label of the chosen option.
        selected_label: String,
        /// Authorized sender ID who clicked the option button.
        answered_by: String,
        /// Structured [`UserQuestionAnswer`] delivered to the question broker.
        answer: UserQuestionAnswer,
    },
}
