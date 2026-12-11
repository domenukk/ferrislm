#![forbid(unsafe_code)]
//! Durable human-decision records (`TABLE_PENDING_DECISIONS`) and MVCC `store_generation`
//! synchronization (`META_STORE_GENERATION_KEY` in `TABLE_META`, `Track L95.F.1`).

use redb::{ReadableDatabase as _, ReadableTable, TableDefinition, WriteTransaction};
use serde::{Deserialize, Serialize};

use crate::{
    error::ChatError,
    overview::{ConversationLiveState, PendingDecisionKind, UnreadBadgeKind},
    redb_store::{RedbTrajectoryStore, TABLE_META, ValueCodec, store_error},
    types::{ConversationId, ConversationSummary},
};

/// `decision_id -> PendingDecisionRecord` (`L95.F.1`).
pub const TABLE_PENDING_DECISIONS: TableDefinition<'_, &str, &[u8]> =
    TableDefinition::new("pending_decisions");

/// Key under which the monotonically increasing MVCC store generation counter (`u64`) lives in [`TABLE_META`] (`L95.F.1`).
pub const META_STORE_GENERATION_KEY: &str = "store_generation";

/// Durable record for a pending `ask_question` prompt (`L95.F.1`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PendingQuestionRecord {
    /// Question identifier matched by `UserQuestionBroker`.
    pub question_id: String,
    /// Conversation identifier.
    pub conversation_id: ConversationId,
    /// Prompt displayed to the user.
    pub prompt: String,
    /// Optional structured choices.
    #[serde(default)]
    pub options: Vec<String>,
    /// Whether freeform text is accepted.
    #[serde(default = "default_true")]
    pub allow_freeform: bool,
    /// Timestamp (ms) when the question was persisted.
    pub created_at_ms: u64,
}

const fn default_true() -> bool {
    true
}

/// Durable record for a pending child subagent escalation (`L95.F.1`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PendingEscalationRecord {
    /// Escalation identifier.
    pub escalation_id: String,
    /// Root conversation identifier.
    pub conversation_id: ConversationId,
    /// Child subagent identifier.
    pub subagent_id: String,
    /// Escalation reason.
    pub reason: String,
    /// Timestamp (ms) when the escalation was persisted.
    pub created_at_ms: u64,
}

/// Durable record for a pending `/plan` mode blueprint approval (`L95.F.1`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PendingPlanApprovalRecord {
    /// Plan identifier.
    pub plan_id: String,
    /// Conversation identifier.
    pub conversation_id: ConversationId,
    /// Plan title.
    pub title: String,
    /// Timestamp (ms) when the plan approval gate was persisted.
    pub created_at_ms: u64,
}

/// Unified durable record stored in [`TABLE_PENDING_DECISIONS`] (`L95.F.1`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PendingDecisionRecord {
    /// Unique decision key (`question_id`, `call_id`, `escalation_id`, or `plan_id`).
    pub decision_id: String,
    /// Conversation blocked on this decision.
    pub conversation_id: ConversationId,
    /// Typed decision payload (`UserQuestion`, `ToolApproval`, `SubagentEscalation`, `PlanApproval`).
    pub decision: PendingDecisionKind,
    /// UTC millisecond timestamp when the decision entered `AwaitingDecision`.
    pub created_at_ms: u64,
    /// Optional suspended turn continuation prompt/context so answering after a cold restart
    /// or cross-process handoff can automatically resume the parked turn (`L95.B.1`, `L95.F.1`).
    #[serde(default)]
    pub suspended_turn_context: Option<String>,
}

impl PendingDecisionRecord {
    /// Creates a new [`PendingDecisionRecord`] from a [`ConversationId`] and [`PendingDecisionKind`].
    #[must_use]
    pub fn new(
        conversation_id: ConversationId,
        decision: PendingDecisionKind,
        created_at_ms: u64,
        suspended_turn_context: Option<String>,
    ) -> Self {
        Self {
            decision_id: decision.decision_id().to_owned(),
            conversation_id,
            decision,
            created_at_ms,
            suspended_turn_context,
        }
    }
}

/// Table name diagnostic tag for [`TABLE_PENDING_DECISIONS`].
const TABLE_NAME_PENDING_DECISIONS: &str = "pending_decisions";
/// Table name diagnostic tag for [`TABLE_META`].
const TABLE_NAME_META: &str = "meta";

/// Increments [`META_STORE_GENERATION_KEY`] inside an active `redb` write transaction and returns the new generation.
pub(crate) fn bump_store_generation_in_txn(
    txn: &WriteTransaction,
    codec: &ValueCodec,
) -> Result<u64, ChatError> {
    let mut meta = txn
        .open_table(TABLE_META)
        .map_err(|err| store_error("open meta for generation bump", err))?;
    let current_gen: u64 = match meta
        .get(META_STORE_GENERATION_KEY)
        .map_err(|err| store_error("get store_generation", err))?
    {
        Some(bytes) => match codec.decode(TABLE_NAME_META, bytes.value()) {
            Ok(val) => val,
            Err(err) if codec.is_encryption_mismatch(&err) => return Err(err),
            Err(err) => {
                tracing::warn!(
                    error = %err,
                    "corrupted store_generation in meta table; resetting counter before bump"
                );
                0
            }
        },
        None => 0,
    };
    let next_gen = current_gen.saturating_add(1);
    let encoded = codec.encode(&next_gen)?;
    let prev = meta
        .insert(META_STORE_GENERATION_KEY, encoded.as_slice())
        .map_err(|err| store_error("insert store_generation", err))?;
    drop(prev);
    Ok(next_gen)
}

impl RedbTrajectoryStore {
    /// Reads the current MVCC `store_generation` counter from [`TABLE_META`] (`0` if never written).
    ///
    /// # Errors
    /// Returns [`ChatError`] if the read transaction fails.
    pub async fn store_generation(&self) -> Result<u64, ChatError> {
        let db = self.db.clone();
        let codec = self.codec.clone();
        tokio::task::spawn_blocking(move || {
            let txn = db
                .begin_read()
                .map_err(|err| store_error("begin read store_generation", err))?;
            let table = txn
                .open_table(TABLE_META)
                .map_err(|err| store_error("open meta", err))?;
            match table
                .get(META_STORE_GENERATION_KEY)
                .map_err(|err| store_error("get store_generation", err))?
            {
                Some(bytes) => match codec.decode(TABLE_NAME_META, bytes.value()) {
                    Ok(val) => Ok(val),
                    Err(err) if codec.is_encryption_mismatch(&err) => Err(err),
                    Err(err) => {
                        tracing::warn!(
                            error = %err,
                            "corrupted store_generation in meta table; returning 0"
                        );
                        Ok(0)
                    }
                },
                None => Ok(0),
            }
        })
        .await
        .map_err(|err| store_error("join store_generation", err))?
    }

    /// Persists a [`PendingDecisionRecord`] in [`TABLE_PENDING_DECISIONS`] and increments
    /// `store_generation` atomically (`L95.F.1`).
    ///
    /// # Errors
    /// Returns [`ChatError`] if encoding or committing the transaction fails.
    pub async fn save_pending_decision(
        &self,
        record: &PendingDecisionRecord,
    ) -> Result<u64, ChatError> {
        let db = self.db.clone();
        let codec = self.codec.clone();
        let record = record.clone();
        tokio::task::spawn_blocking(move || {
            let mut txn = db
                .begin_write()
                .map_err(|err| store_error("begin write save_pending_decision", err))?;
            txn.set_durability(redb::Durability::Immediate)
                .map_err(|err| store_error("set durability", err))?;
            let next_gen = {
                let bytes = codec.encode(&record)?;
                let mut table = txn
                    .open_table(TABLE_PENDING_DECISIONS)
                    .map_err(|err| store_error("open pending_decisions", err))?;
                let prev = table
                    .insert(record.decision_id.as_str(), bytes.as_slice())
                    .map_err(|err| store_error("insert pending_decision", err))?;
                drop(prev);
                bump_store_generation_in_txn(&txn, &codec)?
            };
            txn.commit()
                .map_err(|err| store_error("commit save_pending_decision", err))?;
            Ok(next_gen)
        })
        .await
        .map_err(|err| store_error("join save_pending_decision", err))?
    }

    /// Removes a resolved [`PendingDecisionRecord`] by `decision_id` and increments `store_generation`.
    ///
    /// # Errors
    /// Returns [`ChatError`] if the transaction fails.
    pub async fn remove_pending_decision(
        &self,
        decision_id: &str,
    ) -> Result<Option<PendingDecisionRecord>, ChatError> {
        let db = self.db.clone();
        let codec = self.codec.clone();
        let decision_id = decision_id.to_owned();
        tokio::task::spawn_blocking(move || {
            let mut txn = db
                .begin_write()
                .map_err(|err| store_error("begin write remove_pending_decision", err))?;
            txn.set_durability(redb::Durability::Immediate)
                .map_err(|err| store_error("set durability", err))?;
            let removed = {
                let mut table = txn
                    .open_table(TABLE_PENDING_DECISIONS)
                    .map_err(|err| store_error("open pending_decisions", err))?;
                let old = table
                    .remove(decision_id.as_str())
                    .map_err(|err| store_error("remove pending_decision", err))?;
                let decoded = match old {
                    Some(val) => match codec.decode(TABLE_NAME_PENDING_DECISIONS, val.value()) {
                        Ok(record) => Some(record),
                        Err(err) if codec.is_encryption_mismatch(&err) => return Err(err),
                        Err(err) => {
                            tracing::warn!(
                                decision_id = %decision_id,
                                error = %err,
                                "removed corrupted record from pending_decisions"
                            );
                            None
                        }
                    },
                    None => None,
                };
                let store_gen = bump_store_generation_in_txn(&txn, &codec)?;
                tracing::trace!(store_gen, "bumped redb store generation on decision remove");
                decoded
            };
            txn.commit()
                .map_err(|err| store_error("commit remove_pending_decision", err))?;
            Ok(removed)
        })
        .await
        .map_err(|err| store_error("join remove_pending_decision", err))?
    }

    /// Lists all unresolved [`PendingDecisionRecord`] entries in [`TABLE_PENDING_DECISIONS`].
    ///
    /// # Errors
    /// Returns [`ChatError`] if reading or decoding fails.
    pub async fn list_pending_decisions(&self) -> Result<Vec<PendingDecisionRecord>, ChatError> {
        let db = self.db.clone();
        let codec = self.codec.clone();
        tokio::task::spawn_blocking(move || {
            let txn = db
                .begin_read()
                .map_err(|err| store_error("begin read list_pending_decisions", err))?;
            let table = txn
                .open_table(TABLE_PENDING_DECISIONS)
                .map_err(|err| store_error("open pending_decisions", err))?;
            let mut out = Vec::new();
            for entry in table
                .iter()
                .map_err(|err| store_error("iter pending_decisions", err))?
            {
                let (key, val) =
                    entry.map_err(|err| store_error("read pending_decision entry", err))?;
                match codec
                    .decode::<PendingDecisionRecord>(TABLE_NAME_PENDING_DECISIONS, val.value())
                {
                    Ok(rec) => out.push(rec),
                    Err(err) if codec.is_encryption_mismatch(&err) => return Err(err),
                    Err(err) => {
                        tracing::warn!(
                            decision_id = %key.value(),
                            error = %err,
                            "skipping corrupted record in pending_decisions"
                        );
                    }
                }
            }
            out.sort_by(|a, b| {
                a.created_at_ms
                    .cmp(&b.created_at_ms)
                    .then_with(|| a.decision_id.cmp(&b.decision_id))
            });
            Ok(out)
        })
        .await
        .map_err(|err| store_error("join list_pending_decisions", err))?
    }

    /// Lists unresolved [`PendingDecisionRecord`] entries for a specific conversation.
    ///
    /// # Errors
    /// Returns [`ChatError`] if reading [`TABLE_PENDING_DECISIONS`] fails.
    pub async fn list_pending_decisions_for_conversation(
        &self,
        conv_id: &ConversationId,
    ) -> Result<Vec<PendingDecisionRecord>, ChatError> {
        let all = self.list_pending_decisions().await?;
        Ok(all
            .into_iter()
            .filter(|rec| &rec.conversation_id == conv_id)
            .collect())
    }
}

/// Applies persisted [`PendingDecisionRecord`] entries onto a slice of [`ConversationSummary`] items
/// during cold restart recovery or cross-process `store_generation` synchronization (`L95.F.1`).
pub fn overlay_pending_decisions_on_summaries(
    summaries: &mut [ConversationSummary],
    decisions: &[PendingDecisionRecord],
) {
    for summary in summaries.iter_mut() {
        if let Some(dec) = decisions
            .iter()
            .rev()
            .find(|d| d.conversation_id == summary.id)
        {
            summary.live_state = ConversationLiveState::AwaitingDecision {
                decision: dec.decision.clone(),
                since_ms: dec.created_at_ms,
            };
            summary.unread_badge = UnreadBadgeKind::DecisionRequired;
            summary.last_activity_at_ms = summary.last_activity_at_ms.max(dec.created_at_ms);
            summary.last_message_preview = Some(dec.decision.summary_text());
        } else if matches!(
            summary.live_state,
            ConversationLiveState::Inferring { .. }
                | ConversationLiveState::RunningTools { .. }
                | ConversationLiveState::Queued { .. }
                | ConversationLiveState::AwaitingDecision { .. }
        ) {
            // Transient running states or resolved decisions from a previous process become Idle on cold load.
            summary.live_state = ConversationLiveState::Idle;
            if summary.unread_badge == UnreadBadgeKind::DecisionRequired {
                summary.unread_badge = if summary.unread_turn_count > 0 {
                    UnreadBadgeKind::CompletedUnread
                } else {
                    UnreadBadgeKind::None
                };
            }
        }
    }
}
