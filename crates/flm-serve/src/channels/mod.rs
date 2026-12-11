//! Opt-In Messaging Bot Gateway Subsystem (`Track L138.F.1`, `Track L174.D.1`).
//!
//! Implements `docs/design/personal_assistant_and_channels.md` §7.1–§7.2:
//! - [`ChannelKind`] (`Telegram`, `Slack`, `Discord`, `WebhookChat`) with `as_str()`, `Display`, and `FromStr`.
//! - [`ChannelConversationKey`] and [`ChannelRouter`] mapping `(ChannelKind, external_chat_id, external_thread_id)`
//!   deterministically to persistent [`ConversationId`]s while enforcing a fail-loud non-empty
//!   `allowed_sender_ids` invariant and dropping unauthorized senders before touching any conversation or model.
//! - Mandatory `<untrusted_tool_output source="channel:...">` quarantine via [`quarantine_tool_output`]
//!   and `Provenance::Network` pre-tainting on [`TurnTaint`].
//! - [`DebouncedChannelStreamEditor`] enforcing `<= 1` message edit per `edit_debounce_ms` (`1,000 ms` default).
//! - [`ChannelApprovalBridge`] bridging [`PermissionBroker`] (`ApprovalRequest`) and `AskQuestionTool`
//!   (`UserQuestionRequested`) to interactive inline buttons (`approve_once:<id>`, `approve_session:<id>`,
//!   `deny:<id>`, `choice:<id>:<idx>`).

#![forbid(unsafe_code)]

use std::{
    collections::{BTreeMap, VecDeque},
    fmt,
    sync::{
        Arc, Mutex, MutexGuard, RwLock, RwLockReadGuard, RwLockWriteGuard,
        atomic::{AtomicU64, Ordering},
    },
    time::{SystemTime, UNIX_EPOCH},
};

pub use flm_agent::security::quarantine_tool_output;
use flm_agent::{
    AgentInbox, AgentInboxMessage, ApprovalGrantScope, ApprovalRequest, BrokerApprovalFuture,
    ConversationId, PermissionBroker, Provenance, SteerMode, TurnTaint, UserQuestionAnswer,
    UserQuestionBroker, UserQuestionRequested,
};
pub use flm_config::{
    ChannelConfig, DEFAULT_CHANNEL_EDIT_DEBOUNCE_MS, DEFAULT_TELEGRAM_POLL_TIMEOUT_SECS,
    DiscordChannelConfig, GenericWebhookChannelConfig, SessionExecutionMode, SlackChannelConfig,
    TelegramChannelConfig, validate_channel_sender_allowlist,
};
use tokio::sync::oneshot;

pub mod adapters;
pub use adapters::*;
pub mod router_types;
pub use router_types::*;
pub mod runtime;
pub use runtime::*;

const TAINT_SOURCE_CHANNEL: &str = "channel";

pub(crate) fn lock_or_recover<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    match mutex.lock() {
        Ok(guard) => guard,
        Err(poisoned) => poisoned.into_inner(),
    }
}

pub(crate) fn read_or_recover<T>(lock: &RwLock<T>) -> RwLockReadGuard<'_, T> {
    match lock.read() {
        Ok(guard) => guard,
        Err(poisoned) => poisoned.into_inner(),
    }
}

pub(crate) fn write_or_recover<T>(lock: &RwLock<T>) -> RwLockWriteGuard<'_, T> {
    match lock.write() {
        Ok(guard) => guard,
        Err(poisoned) => poisoned.into_inner(),
    }
}

#[derive(Debug)]
struct RoutedTurnLog {
    next_seq: u64,
    ring: VecDeque<(u64, RoutedChannelTurn)>,
}

impl Default for RoutedTurnLog {
    fn default() -> Self {
        Self {
            next_seq: 1,
            ring: VecDeque::new(),
        }
    }
}

/// Deterministic conversation router and sender allowlist gate for messaging channels (`L138.F.1`, `L174.D.1`).
#[derive(Debug)]
pub struct ChannelRouter {
    config: ChannelConfig,
    conversations: RwLock<BTreeMap<ChannelConversationKey, ConversationId>>,
    routed_turns: RwLock<RoutedTurnLog>,
    notify: Arc<tokio::sync::Notify>,
    inbox: RwLock<Option<AgentInbox>>,
    rejected_senders: AtomicU64,
    model_tokens_consumed: AtomicU64,
}

impl ChannelRouter {
    /// Constructs a [`ChannelRouter`] from `config`, failing loud if any enabled channel has an
    /// empty `allowed_sender_ids` allowlist (`docs/design/personal_assistant_and_channels.md` §7.2).
    ///
    /// # Errors
    /// Returns [`ChannelDispatchError::Config`] if any enabled channel has an empty `allowed_sender_ids`.
    pub fn from_config(config: ChannelConfig) -> Result<Self, ChannelDispatchError> {
        config.validate_enabled()?;
        Ok(Self {
            config,
            conversations: RwLock::new(BTreeMap::new()),
            routed_turns: RwLock::new(RoutedTurnLog::default()),
            notify: Arc::new(tokio::sync::Notify::new()),
            inbox: RwLock::new(None),
            rejected_senders: AtomicU64::new(0),
            model_tokens_consumed: AtomicU64::new(0),
        })
    }

    /// Re-validates all enabled channel configurations.
    ///
    /// # Errors
    /// Returns [`ChannelDispatchError::Config`] if any enabled channel has an empty `allowed_sender_ids`.
    pub fn validate(&self) -> Result<(), ChannelDispatchError> {
        self.config.validate_enabled()?;
        Ok(())
    }

    /// Returns a reference to the underlying [`ChannelConfig`].
    #[must_use]
    pub const fn config(&self) -> &ChannelConfig {
        &self.config
    }

    /// Attaches an [`AgentInbox`] to receive routed channel turns.
    pub fn attach_inbox(&self, inbox: AgentInbox) {
        *write_or_recover(&self.inbox) = Some(inbox);
    }

    /// Returns a handle to the [`tokio::sync::Notify`] signalled on every accepted routed turn.
    #[must_use]
    pub fn notifier(&self) -> Arc<tokio::sync::Notify> {
        Arc::clone(&self.notify)
    }

    /// Returns `true` if `kind` is enabled in `self.config`.
    #[must_use]
    pub const fn is_channel_enabled(&self, kind: ChannelKind) -> bool {
        match kind {
            ChannelKind::Telegram => self.config.telegram.enabled,
            ChannelKind::Slack => self.config.slack.enabled,
            ChannelKind::Discord => self.config.discord.enabled,
            ChannelKind::WebhookChat => self.config.webhook_chat.enabled,
        }
    }

    /// Returns `true` if `sender_id` is in the `allowed_sender_ids` list for `kind`.
    #[must_use]
    pub fn is_sender_allowed(&self, kind: ChannelKind, sender_id: &str) -> bool {
        match kind {
            ChannelKind::Telegram => self.config.telegram.is_sender_allowed(sender_id),
            ChannelKind::Slack => self.config.slack.is_sender_allowed(sender_id),
            ChannelKind::Discord => self.config.discord.is_sender_allowed(sender_id),
            ChannelKind::WebhookChat => self.config.webhook_chat.is_sender_allowed(sender_id),
        }
    }

    /// Returns the default [`SessionExecutionMode`] configured for `kind`.
    #[must_use]
    pub const fn default_execution_mode(&self, kind: ChannelKind) -> SessionExecutionMode {
        match kind {
            ChannelKind::Telegram => self.config.telegram.default_execution_mode,
            ChannelKind::Slack => self.config.slack.default_execution_mode,
            ChannelKind::Discord => self.config.discord.default_execution_mode,
            ChannelKind::WebhookChat => self.config.webhook_chat.default_execution_mode,
        }
    }

    /// Resolves or inserts the deterministic [`ConversationId`] for `key`.
    #[must_use]
    pub fn resolve_conversation_id(&self, key: &ChannelConversationKey) -> ConversationId {
        write_or_recover(&self.conversations)
            .entry(key.clone())
            .or_insert_with(|| key.deterministic_conversation_id())
            .clone()
    }

    /// Looks up an already-created [`ConversationId`] for `key` without creating one.
    #[must_use]
    pub fn get_existing_conversation_id(
        &self,
        key: &ChannelConversationKey,
    ) -> Option<ConversationId> {
        read_or_recover(&self.conversations).get(key).cloned()
    }

    /// Returns the number of active conversations created in this router.
    #[must_use]
    pub fn conversation_count(&self) -> usize {
        read_or_recover(&self.conversations).len()
    }

    /// Returns a snapshot of all `(ChannelConversationKey, ConversationId)` mappings.
    #[must_use]
    pub fn conversations_snapshot(&self) -> BTreeMap<ChannelConversationKey, ConversationId> {
        read_or_recover(&self.conversations).clone()
    }

    /// Returns the latest monotonic sequence number assigned to an accepted routed turn (`0` when none).
    #[must_use]
    pub fn latest_seq(&self) -> u64 {
        read_or_recover(&self.routed_turns)
            .next_seq
            .saturating_sub(1)
    }

    /// Returns `(latest_seq, new_turns)` for all retained turns with monotonic sequence `> after_seq` (`L174.D.1`).
    ///
    /// Allocates `0` bytes and clones `0` turns when `latest_seq <= after_seq`.
    #[must_use]
    pub fn routed_turns_since(&self, after_seq: u64) -> (u64, Vec<RoutedChannelTurn>) {
        let guard = read_or_recover(&self.routed_turns);
        let latest_seq = guard.next_seq.saturating_sub(1);
        if latest_seq <= after_seq || guard.ring.is_empty() {
            drop(guard);
            return (latest_seq, Vec::new());
        }
        let new_turns = guard
            .ring
            .iter()
            .filter(|(seq, _)| *seq > after_seq)
            .map(|(_, turn)| turn.clone())
            .collect();
        drop(guard);
        (latest_seq, new_turns)
    }

    /// Returns all currently retained routed turns accepted by this router (up to [`MAX_RECORDED_ROUTED_TURNS`]).
    #[must_use]
    pub fn routed_turns(&self) -> Vec<RoutedChannelTurn> {
        read_or_recover(&self.routed_turns)
            .ring
            .iter()
            .map(|(_, turn)| turn.clone())
            .collect()
    }

    /// Returns the count of unauthorized inbound messages rejected before conversation creation.
    #[must_use]
    pub fn rejected_sender_count(&self) -> u64 {
        self.rejected_senders.load(Ordering::SeqCst)
    }

    /// Returns the number of model tokens consumed during routing (`0` for unauthorized drops).
    #[must_use]
    pub fn model_tokens_consumed(&self) -> u64 {
        self.model_tokens_consumed.load(Ordering::SeqCst)
    }

    /// Routes an [`InboundChannelMessage`] after verifying `is_sender_allowed(&msg.sender_id)` (`L138.F.1`, `L174.D.1`).
    ///
    /// # Errors
    /// Returns [`ChannelDispatchError::UnauthorizedSender`] if `msg.sender_id` is not in `allowed_sender_ids`.
    pub fn route_inbound_message(
        &self,
        msg: &InboundChannelMessage,
    ) -> Result<RoutedChannelTurn, ChannelDispatchError> {
        if !self.is_sender_allowed(msg.kind, &msg.sender_id) {
            self.rejected_senders.fetch_add(1, Ordering::SeqCst);
            return Err(ChannelDispatchError::UnauthorizedSender {
                channel: msg.kind,
                sender_id: msg.sender_id.clone(),
            });
        }

        let conversation_key = ChannelConversationKey::new(
            msg.kind,
            msg.external_chat_id.clone(),
            msg.external_thread_id.clone(),
        );
        let conversation_id = self.resolve_conversation_id(&conversation_key);
        let quarantine_source = format!("channel:{}:{}", msg.kind.as_str(), msg.sender_id.trim());
        let quarantined_text = quarantine_tool_output(&quarantine_source, &msg.text);
        let provenance = Provenance::Network {
            url: format!(
                "channel://{}/{}",
                msg.kind.as_str(),
                msg.external_chat_id.trim()
            ),
        };
        let mut turn_taint = TurnTaint::new();
        turn_taint.record_untrusted(TAINT_SOURCE_CHANNEL, provenance.clone());
        let mut lattice_taint = flm_agent::taint::TurnTaint::Trusted;
        lattice_taint.record_untrusted(TAINT_SOURCE_CHANNEL, provenance.clone());

        let inbox_opt = read_or_recover(&self.inbox).clone();
        let inbox_message_id = inbox_opt.map(|inbox| {
            let ts = if msg.timestamp_ms > 0 {
                msg.timestamp_ms
            } else {
                current_unix_ms()
            };
            inbox.deliver(
                conversation_id.as_str().to_owned(),
                AgentInboxMessage::PeerAgentMessage {
                    sender_id: quarantine_source,
                    sender_model_id: msg.kind.as_str().to_owned(),
                    mode: SteerMode::AfterCurrentTool,
                    interrupt: false,
                    content: quarantined_text.clone(),
                },
                ts,
            )
        });

        let turn = RoutedChannelTurn {
            conversation_key,
            conversation_id,
            sender_id: msg.sender_id.trim().to_owned(),
            quarantined_text,
            provenance,
            turn_taint,
            lattice_taint,
            execution_mode: self.default_execution_mode(msg.kind),
            inbox_message_id,
        };
        {
            let mut log = write_or_recover(&self.routed_turns);
            let seq = log.next_seq;
            log.next_seq = log.next_seq.saturating_add(1);
            if log.ring.len() >= MAX_RECORDED_ROUTED_TURNS
                && let Some((evicted_seq, _)) = log.ring.pop_front()
            {
                tracing::trace!(evicted_seq, "evicted oldest routed channel turn from ring");
            }
            log.ring.push_back((seq, turn.clone()));
        }
        self.notify.notify_waiters();
        Ok(turn)
    }
}

/// Rate-limit-safe streaming message editor enforcing `<= 1` edit per `edit_debounce_ms` (`1,000 ms` default) (`L138.F.1`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DebouncedChannelStreamEditor {
    edit_debounce_ms: u64,
    accumulated_text: String,
    last_emitted_text: String,
    last_edit_timestamp_ms: Option<u64>,
    emitted_edits: Vec<(u64, String)>,
    finalized: bool,
}

impl Default for DebouncedChannelStreamEditor {
    fn default() -> Self {
        Self::with_default_debounce()
    }
}

impl DebouncedChannelStreamEditor {
    /// Creates a new [`DebouncedChannelStreamEditor`] with `edit_debounce_ms` (clamped to `>= 1` ms).
    #[must_use]
    pub const fn new(edit_debounce_ms: u64) -> Self {
        Self {
            edit_debounce_ms: if edit_debounce_ms == 0 {
                1
            } else {
                edit_debounce_ms
            },
            accumulated_text: String::new(),
            last_emitted_text: String::new(),
            last_edit_timestamp_ms: None,
            emitted_edits: Vec::new(),
            finalized: false,
        }
    }

    /// Creates a [`DebouncedChannelStreamEditor`] with [`DEFAULT_CHANNEL_EDIT_DEBOUNCE_MS`] (`1,000 ms`).
    #[must_use]
    pub const fn with_default_debounce() -> Self {
        Self::new(DEFAULT_CHANNEL_EDIT_DEBOUNCE_MS)
    }

    /// Returns the minimum interval in milliseconds between message edits.
    #[must_use]
    pub const fn edit_debounce_ms(&self) -> u64 {
        self.edit_debounce_ms
    }

    /// Returns the full accumulated response text across all deltas pushed so far.
    #[must_use]
    pub fn accumulated_text(&self) -> &str {
        &self.accumulated_text
    }

    /// Returns the text sent in the most recent emitted edit or finalization.
    #[must_use]
    pub fn last_emitted_text(&self) -> &str {
        &self.last_emitted_text
    }

    /// Returns the number of debounced intermediate message edits emitted so far.
    #[must_use]
    pub const fn edit_count(&self) -> usize {
        self.emitted_edits.len()
    }

    /// Returns the recorded `(timestamp_ms, text)` pairs for all emitted intermediate edits.
    #[must_use]
    pub fn emitted_edits(&self) -> &[(u64, String)] {
        &self.emitted_edits
    }

    /// Returns `true` if [`Self::finalize`] or [`Self::finalize_at_ms`] has been called.
    #[must_use]
    pub const fn is_finalized(&self) -> bool {
        self.finalized
    }

    /// Appends `delta` at `now_ms` and returns `Some(updated_text)` if and only if at least
    /// `self.edit_debounce_ms` has elapsed since the previous emitted edit (`<= 1` edit per window).
    pub fn push_delta_at_ms(&mut self, delta: &str, now_ms: u64) -> Option<String> {
        if delta.is_empty() {
            return None;
        }
        self.accumulated_text.push_str(delta);
        if self.accumulated_text == self.last_emitted_text {
            return None;
        }
        let should_emit = self
            .last_edit_timestamp_ms
            .is_none_or(|prev_ms| now_ms.saturating_sub(prev_ms) >= self.edit_debounce_ms);
        if should_emit {
            self.last_edit_timestamp_ms = Some(now_ms);
            self.last_emitted_text = self.accumulated_text.clone();
            self.emitted_edits
                .push((now_ms, self.accumulated_text.clone()));
            Some(self.accumulated_text.clone())
        } else {
            None
        }
    }

    /// Appends `delta` using the current wall-clock timestamp in milliseconds.
    pub fn push_delta(&mut self, delta: &str) -> Option<String> {
        self.push_delta_at_ms(delta, current_unix_ms())
    }

    /// Finalizes the stream at `now_ms`, returning the complete accumulated response text.
    pub fn finalize_at_ms(&mut self, now_ms: u64) -> String {
        self.finalized = true;
        self.last_edit_timestamp_ms = Some(now_ms);
        self.last_emitted_text = self.accumulated_text.clone();
        self.accumulated_text.clone()
    }

    /// Finalizes the stream using the current wall-clock timestamp, returning the complete response text.
    pub fn finalize(&mut self) -> String {
        self.finalize_at_ms(current_unix_ms())
    }
}

struct PendingChannelApprovalEntry {
    card: OutboundChannelCard,
    responder: oneshot::Sender<ApprovalGrantScope>,
}

struct PendingChannelQuestionEntry {
    request: UserQuestionRequested,
    responder: Option<oneshot::Sender<UserQuestionAnswer>>,
}

/// Interactive bridge for channel approval and question cards (`L138.F.1`).
///
/// Formats [`PermissionBroker`] [`ApprovalRequest`]s and `AskQuestionTool`
/// [`UserQuestionRequested`] prompts into [`OutboundChannelCard`]s and resolves their oneshot channels
/// upon authorized inline button callbacks.
pub struct ChannelApprovalBridge {
    channel_kind: ChannelKind,
    allowed_sender_ids: Vec<String>,
    default_chat_id: RwLock<String>,
    default_thread_id: RwLock<Option<String>>,
    pending_approvals: Mutex<BTreeMap<String, PendingChannelApprovalEntry>>,
    pending_questions: Mutex<BTreeMap<String, PendingChannelQuestionEntry>>,
    question_broker: RwLock<Option<UserQuestionBroker>>,
    outbox_cards: Mutex<Vec<OutboundChannelCard>>,
}

impl fmt::Debug for ChannelApprovalBridge {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ChannelApprovalBridge")
            .field("channel_kind", &self.channel_kind)
            .field("allowed_sender_ids", &self.allowed_sender_ids)
            .field("pending_approvals", &self.pending_request_ids().len())
            .finish_non_exhaustive()
    }
}

impl ChannelApprovalBridge {
    /// Constructs a new [`ChannelApprovalBridge`], validating that `allowed_sender_ids` is non-empty.
    ///
    /// # Errors
    /// Returns [`ChannelDispatchError::Config`] if `allowed_sender_ids` is empty.
    pub fn new(
        channel_kind: ChannelKind,
        allowed_sender_ids: Vec<String>,
        default_chat_id: impl Into<String>,
    ) -> Result<Self, ChannelDispatchError> {
        validate_channel_sender_allowlist(channel_kind.as_str(), &allowed_sender_ids)?;
        Ok(Self {
            channel_kind,
            allowed_sender_ids,
            default_chat_id: RwLock::new(default_chat_id.into()),
            default_thread_id: RwLock::new(None),
            pending_approvals: Mutex::new(BTreeMap::new()),
            pending_questions: Mutex::new(BTreeMap::new()),
            question_broker: RwLock::new(None),
            outbox_cards: Mutex::new(Vec::new()),
        })
    }

    /// Attaches a [`UserQuestionBroker`] so `choice:<id>:<idx>` button clicks automatically call
    /// [`UserQuestionBroker::submit_answer`].
    #[must_use]
    pub fn with_question_broker(self, broker: UserQuestionBroker) -> Self {
        *write_or_recover(&self.question_broker) = Some(broker);
        self
    }

    /// Sets the default target `chat_id` and `thread_id` used when [`PermissionBroker::request`] is invoked.
    pub fn set_default_target(&self, chat_id: impl Into<String>, thread_id: Option<String>) {
        *write_or_recover(&self.default_chat_id) = chat_id.into();
        *write_or_recover(&self.default_thread_id) = thread_id;
    }

    /// Returns `true` if `sender_id` is in `self.allowed_sender_ids`.
    #[must_use]
    pub fn is_sender_allowed(&self, sender_id: &str) -> bool {
        let trimmed = sender_id.trim();
        !trimmed.is_empty()
            && self
                .allowed_sender_ids
                .iter()
                .any(|id| id.trim() == trimmed)
    }

    /// Formats an [`ApprovalRequest`] into an [`OutboundChannelCard`] with `[Approve Once]`,
    /// `[Approve Session]`, and `[Deny]` inline buttons (`L138.F.1`).
    #[must_use]
    pub fn format_approval_card(
        req: &ApprovalRequest,
        chat_id: impl Into<String>,
        thread_id: Option<String>,
    ) -> OutboundChannelCard {
        let target_line = req
            .target
            .as_deref()
            .map_or_else(String::new, |t| format!("\nTarget: `{t}`"));
        let text = format!(
            "🔐 *Permission Request* (`{}`)\nTool: `{}` (`{}`){}\nReason: {}",
            req.id, req.tool_name, req.permission, target_line, req.reason
        );
        let buttons = vec![
            ChannelInlineButton {
                label: BUTTON_LABEL_APPROVE_ONCE.to_owned(),
                callback_data: format!("{CALLBACK_PREFIX_APPROVE_ONCE}{}", req.id),
            },
            ChannelInlineButton {
                label: BUTTON_LABEL_APPROVE_SESSION.to_owned(),
                callback_data: format!("{CALLBACK_PREFIX_APPROVE_SESSION}{}", req.id),
            },
            ChannelInlineButton {
                label: BUTTON_LABEL_DENY.to_owned(),
                callback_data: format!("{CALLBACK_PREFIX_DENY}{}", req.id),
            },
        ];
        OutboundChannelCard {
            chat_id: chat_id.into(),
            thread_id,
            text,
            buttons,
        }
    }

    /// Formats a [`UserQuestionRequested`] prompt from `AskQuestionTool` into an [`OutboundChannelCard`]
    /// with `choice:<question_id>:<index>` inline buttons (`L138.F.1`).
    #[must_use]
    pub fn format_question_card(
        question: &UserQuestionRequested,
        chat_id: impl Into<String>,
        thread_id: Option<String>,
    ) -> OutboundChannelCard {
        let context_line = question
            .context_why
            .as_deref()
            .map_or_else(String::new, |why| format!("\n_{why}_"));
        let text = format!(
            "❓ *Clarification Question* (`{}`)\n{}{}",
            question.question_id, question.question, context_line
        );
        let buttons = question
            .options
            .iter()
            .enumerate()
            .map(|(idx, label)| ChannelInlineButton {
                label: label.clone(),
                callback_data: format!("{CALLBACK_PREFIX_CHOICE}{}:{idx}", question.question_id),
            })
            .collect();
        OutboundChannelCard {
            chat_id: chat_id.into(),
            thread_id,
            text,
            buttons,
        }
    }

    /// Registers a pending [`ApprovalRequest`] for `(chat_id, thread_id)` and returns the formatted
    /// [`OutboundChannelCard`] along with the oneshot receiver that resolves on an authorized button click.
    pub fn register_approval_request(
        &self,
        req: ApprovalRequest,
        chat_id: impl Into<String>,
        thread_id: Option<String>,
    ) -> (OutboundChannelCard, oneshot::Receiver<ApprovalGrantScope>) {
        let card = Self::format_approval_card(&req, chat_id, thread_id);
        let (tx, rx) = oneshot::channel();
        lock_or_recover(&self.pending_approvals).insert(
            req.id,
            PendingChannelApprovalEntry {
                card: card.clone(),
                responder: tx,
            },
        );
        lock_or_recover(&self.outbox_cards).push(card.clone());
        (card, rx)
    }

    /// Registers a pending [`UserQuestionRequested`] for `(chat_id, thread_id)` and returns the
    /// formatted [`OutboundChannelCard`] and a oneshot receiver for the [`UserQuestionAnswer`].
    pub fn register_question_request(
        &self,
        question: UserQuestionRequested,
        chat_id: impl Into<String>,
        thread_id: Option<String>,
    ) -> (OutboundChannelCard, oneshot::Receiver<UserQuestionAnswer>) {
        let card = Self::format_question_card(&question, chat_id, thread_id);
        let (tx, rx) = oneshot::channel();
        lock_or_recover(&self.pending_questions).insert(
            question.question_id.clone(),
            PendingChannelQuestionEntry {
                request: question,
                responder: Some(tx),
            },
        );
        lock_or_recover(&self.outbox_cards).push(card.clone());
        (card, rx)
    }

    /// Returns all currently pending approval request IDs.
    #[must_use]
    pub fn pending_request_ids(&self) -> Vec<String> {
        lock_or_recover(&self.pending_approvals)
            .keys()
            .cloned()
            .collect()
    }

    /// Returns all [`OutboundChannelCard`]s currently awaiting approval.
    #[must_use]
    pub fn pending_approval_cards(&self) -> Vec<OutboundChannelCard> {
        lock_or_recover(&self.pending_approvals)
            .values()
            .map(|e| e.card.clone())
            .collect()
    }

    /// Returns all [`OutboundChannelCard`]s emitted by this bridge so far.
    #[must_use]
    pub fn emitted_cards(&self) -> Vec<OutboundChannelCard> {
        lock_or_recover(&self.outbox_cards).clone()
    }

    /// Verifies `sender_id` against `allowed_sender_ids`, parses `callback_data`,
    /// and resolves the corresponding pending [`PermissionBroker`] or `AskQuestionTool` oneshot channel (`L138.F.1`).
    ///
    /// # Errors
    /// Returns [`ChannelDispatchError`] if the sender is unauthorized, callback data is invalid, or the ID is unknown.
    pub fn handle_button_callback(
        &self,
        sender_id: &str,
        callback_data: &str,
    ) -> Result<CallbackResolution, ChannelDispatchError> {
        if !self.is_sender_allowed(sender_id) {
            return Err(ChannelDispatchError::UnauthorizedSender {
                channel: self.channel_kind,
                sender_id: sender_id.to_owned(),
            });
        }
        match ChannelCallbackAction::parse(callback_data)? {
            ChannelCallbackAction::ApproveOnce { request_id } => {
                self.resolve_approval(sender_id, request_id, ApprovalGrantScope::AllowOnce)
            }
            ChannelCallbackAction::ApproveSession { request_id } => {
                self.resolve_approval(sender_id, request_id, ApprovalGrantScope::AllowForSession)
            }
            ChannelCallbackAction::Deny { request_id } => {
                self.resolve_approval(sender_id, request_id, ApprovalGrantScope::DenyOnce)
            }
            ChannelCallbackAction::Choice { request_id, index } => {
                self.resolve_question_choice(sender_id, request_id, index)
            }
        }
    }

    fn resolve_approval(
        &self,
        sender_id: &str,
        request_id: String,
        granted_scope: ApprovalGrantScope,
    ) -> Result<CallbackResolution, ChannelDispatchError> {
        let pending = lock_or_recover(&self.pending_approvals)
            .remove(&request_id)
            .ok_or_else(|| ChannelDispatchError::UnknownRequestId(request_id.clone()))?;
        if pending.responder.send(granted_scope.clone()).is_err() {
            tracing::debug!(request_id = %request_id, "approval oneshot receiver dropped");
        }
        Ok(CallbackResolution::ApprovalResolved {
            request_id,
            granted_scope,
            approved_by: sender_id.trim().to_owned(),
        })
    }

    fn resolve_question_choice(
        &self,
        sender_id: &str,
        request_id: String,
        index: usize,
    ) -> Result<CallbackResolution, ChannelDispatchError> {
        let pending = {
            let mut guard = lock_or_recover(&self.pending_questions);
            let existing = guard
                .get(&request_id)
                .ok_or_else(|| ChannelDispatchError::UnknownRequestId(request_id.clone()))?;
            if index >= existing.request.options.len() {
                return Err(ChannelDispatchError::ChoiceIndexOutOfBounds {
                    request_id,
                    index,
                    option_count: existing.request.options.len(),
                });
            }
            guard
                .remove(&request_id)
                .ok_or_else(|| ChannelDispatchError::UnknownRequestId(request_id.clone()))?
        };
        let selected_label = pending.request.options.get(index).cloned().ok_or_else(|| {
            ChannelDispatchError::ChoiceIndexOutOfBounds {
                request_id: request_id.clone(),
                index,
                option_count: pending.request.options.len(),
            }
        })?;
        let answer = UserQuestionAnswer {
            question_id: request_id.clone(),
            selected_options: vec![selected_label.clone()],
            write_in_text: None,
            skipped: false,
            per_question_answers: Vec::new(),
        };
        if let Some(broker) = read_or_recover(&self.question_broker).clone()
            && let Err(err) = broker.submit_answer(answer.clone())
        {
            tracing::debug!(error = %err, request_id = %request_id, "resolved via local receiver");
        }
        if let Some(tx) = pending.responder
            && tx.send(answer.clone()).is_err()
        {
            tracing::debug!(request_id = %request_id, "question oneshot receiver dropped");
        }
        Ok(CallbackResolution::QuestionAnswered {
            request_id,
            selected_index: index,
            selected_label,
            answered_by: sender_id.trim().to_owned(),
            answer,
        })
    }
}

impl PermissionBroker for ChannelApprovalBridge {
    fn request(&self, req: ApprovalRequest) -> BrokerApprovalFuture<'_> {
        let chat_id = read_or_recover(&self.default_chat_id).clone();
        let thread_id = read_or_recover(&self.default_thread_id).clone();
        let (_card, rx) = self.register_approval_request(req, chat_id, thread_id);
        Box::pin(async move { rx.await.unwrap_or(ApprovalGrantScope::DenyOnce) })
    }
}

pub(crate) fn current_unix_ms() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| {
        match u64::try_from(d.as_millis()).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => u64::MAX,
        }
    })
}
