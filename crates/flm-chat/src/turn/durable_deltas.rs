//! Durable streaming deltas and group-commit buffering (`L69.D.2`).
//!
//! Design: `docs/design/persistence_and_resume.md` §3.2.
//!
//! The generation turn is an append-only log of events (`TurnStarted`, `AssistantDelta`,
//! `ThinkingDelta`, `ToolCall`, `ToolResult`, `TurnCommitted`).
//! While streaming, delta chunks are buffered in memory and flushed to persistent storage
//! every `<= 50 ms` or 16 tokens (whichever comes first).
//! Readers materialize the in-flight or interrupted message by loading the snapshot and
//! replaying flushed deltas from the log.
//! When a turn finishes, `commit_turn` compacts the trailing deltas for that turn in the log
//! into consolidated records, followed by `TurnCommitted`.

use std::{
    sync::Arc,
    time::{Duration, Instant},
};

use fast_rands::{Rand as _, RomuDuoJrRand};
use flm_agent::DurableGenerationCheckpoint;
/// Default page alignment stride (in tokens) for fine-grained generation checkpoints (`L69.E.1`).
pub use flm_config::CHECKPOINT_STRIDE;

use crate::{
    error::ChatError,
    events::{ChatEvent, ChatEventRecord, EventId},
    session_state::{InFlightTurnRef, SessionState},
    store::ConversationStore,
    tree::ConversationTree,
    types::{ConversationId, TurnId, current_timestamp_millis, current_timestamp_secs},
};

/// Configuration and PRNG context for periodic generation checkpointing (`L69.E.1`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CheckpointContext {
    /// Agent or execution run ID.
    pub run_id: String,
    /// 0-based turn index within the conversation trajectory.
    pub turn_index: usize,
    /// Model identifier (e.g. `"edge0-8b"`, `"edge0-35b"`).
    pub model_id: String,
    /// Snapshot ID in `KvSnapshotStore` holding GQA KV pages and recurrent state.
    pub radix_kv_snapshot_id: String,
    /// Fast deterministic PRNG seed state (`fast_rands`) for bit-exact continuation.
    pub rng_seed_state: u64,
    /// Token stride for periodic checkpointing (default: 16).
    pub stride: usize,
}

impl CheckpointContext {
    /// Creates a new [`CheckpointContext`] with default 16-token checkpoint stride.
    #[must_use]
    pub fn new(
        run_id: impl Into<String>,
        turn_index: usize,
        model_id: impl Into<String>,
        radix_kv_snapshot_id: impl Into<String>,
        rng_seed_state: u64,
    ) -> Self {
        Self {
            run_id: run_id.into(),
            turn_index,
            model_id: model_id.into(),
            radix_kv_snapshot_id: radix_kv_snapshot_id.into(),
            rng_seed_state,
            stride: flm_config::SessionConfig::default().checkpoint_stride,
        }
    }

    /// Overrides the checkpoint stride in tokens.
    #[must_use]
    pub const fn with_stride(mut self, stride: usize) -> Self {
        self.stride = stride;
        self
    }
}

/// Maximum latency in milliseconds before buffered deltas are flushed to persistent storage.
pub const GROUP_COMMIT_MAX_LATENCY_MS: u64 = 50;

/// Streaming turn group-commit latency budget in milliseconds (reduces per-token `F_FULLFSYNC` stalls
/// while remaining inside the ~300 ms crash-resume durability window).
pub const STREAMING_GROUP_COMMIT_MAX_LATENCY_MS: u64 = 200;

/// Maximum latency before buffered deltas are flushed to persistent storage.
pub const GROUP_COMMIT_MAX_LATENCY: Duration = Duration::from_millis(GROUP_COMMIT_MAX_LATENCY_MS);

/// Maximum token count threshold that triggers an immediate group-commit flush.
pub const GROUP_COMMIT_TOKEN_THRESHOLD: usize = 16;

/// Prefix for compacted thinking delta event IDs.
const EVENT_ID_PREFIX_THINKING: &str = "compacted_thinking_";

/// Prefix for compacted assistant delta event IDs.
const EVENT_ID_PREFIX_ASSISTANT: &str = "compacted_assistant_";

/// Prefix for turn committed event IDs.
const EVENT_ID_PREFIX_COMMITTED: &str = "committed_";

/// Prefix for streaming delta event IDs.
const EVENT_ID_PREFIX_DELTA: &str = "evt_";

/// The result of pushing a delta chunk to [`GroupCommitBuffer`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PushResult {
    /// The delta chunk was buffered in memory and has not yet been flushed.
    Buffered,
    /// The delta buffer reached threshold or latency and was flushed to persistent store.
    Flushed {
        /// Number of events written to the store during this flush.
        events_written: usize,
        /// Total tokens flushed during this flush.
        tokens_flushed: usize,
    },
}

/// Summary statistics returned upon turn commit and delta compaction.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CompactionSummary {
    /// Number of individual delta records in the store before compaction.
    pub deltas_before: usize,
    /// Number of delta records in the store after compaction.
    pub deltas_after: usize,
    /// Total assistant tokens consolidated into the final record.
    pub total_assistant_tokens: usize,
    /// Total thinking tokens consolidated into the final record.
    pub total_thinking_tokens: usize,
    /// The turn identifier that was committed.
    pub committed_turn_id: TurnId,
}

/// Group-commit buffer for durable streaming deltas (`L69.D.2`).
pub struct GroupCommitBuffer {
    conv_id: ConversationId,
    turn_id: TurnId,
    store: Arc<dyn ConversationStore>,
    checkpoint_context: Option<CheckpointContext>,
    all_accumulated_tokens: Vec<u32>,
    all_accumulated_assistant_text: String,
    all_accumulated_thinking_text: String,
    last_checkpoint_tokens: usize,
    pending_assistant_tokens: Vec<u32>,
    pending_assistant_text: String,
    pending_thinking_tokens: Vec<u32>,
    pending_thinking_text: String,
    first_buffered_at: Option<Instant>,
    max_latency: Duration,
    next_seq: u64,
    flushed_events_count: usize,
    flushed_tokens_count: usize,
    is_committed: bool,
}

impl std::fmt::Debug for GroupCommitBuffer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GroupCommitBuffer")
            .field("conv_id", &self.conv_id)
            .field("turn_id", &self.turn_id)
            .field("buffered_tokens", &self.buffered_tokens_count())
            .field("flushed_events", &self.flushed_events_count)
            .field("flushed_tokens", &self.flushed_tokens_count)
            .field("last_checkpoint_tokens", &self.last_checkpoint_tokens)
            .field("is_committed", &self.is_committed)
            .finish_non_exhaustive()
    }
}

impl GroupCommitBuffer {
    /// Creates a new [`GroupCommitBuffer`] for a given conversation and turn.
    #[must_use]
    pub fn new(
        conv_id: ConversationId,
        turn_id: TurnId,
        store: Arc<dyn ConversationStore>,
    ) -> Self {
        Self {
            conv_id,
            turn_id,
            store,
            checkpoint_context: None,
            all_accumulated_tokens: Vec::new(),
            all_accumulated_assistant_text: String::new(),
            all_accumulated_thinking_text: String::new(),
            last_checkpoint_tokens: 0,
            pending_assistant_tokens: Vec::new(),
            pending_assistant_text: String::new(),
            pending_thinking_tokens: Vec::new(),
            pending_thinking_text: String::new(),
            first_buffered_at: None,
            max_latency: GROUP_COMMIT_MAX_LATENCY,
            next_seq: 0,
            flushed_events_count: 0,
            flushed_tokens_count: 0,
            is_committed: false,
        }
    }

    /// Creates a [`GroupCommitBuffer`] with checkpointing enabled and `in_flight` set.
    ///
    /// # Errors
    /// Returns [`ChatError`] if persisting initial in-flight session state fails.
    pub async fn new_with_checkpoints(
        conv_id: ConversationId,
        turn_id: TurnId,
        store: Arc<dyn ConversationStore>,
        context: CheckpointContext,
    ) -> Result<Self, ChatError> {
        let mut buffer = Self::new(conv_id, turn_id, store);
        buffer.enable_checkpoints(context).await?;
        Ok(buffer)
    }

    /// Enables periodic generation checkpointing backed by `store` and sets
    /// the turn to `in_flight` in persisted [`SessionState`].
    ///
    /// # Errors
    /// Returns [`ChatError`] if reading or updating session state fails.
    pub async fn enable_checkpoints(
        &mut self,
        context: CheckpointContext,
    ) -> Result<(), ChatError> {
        let mut session: SessionState = self
            .store
            .get_session_state()
            .await?
            .unwrap_or_else(SessionState::default);
        session.upsert_in_flight(InFlightTurnRef::new(
            self.conv_id.clone(),
            self.turn_id.clone(),
            current_timestamp_secs(),
        ));
        session.radix_kv_snapshots.insert(
            self.turn_id.clone(),
            crate::session_state::RadixKvSnapshotId::new(context.radix_kv_snapshot_id.clone()),
        );
        self.store.put_session_state(&session).await?;

        self.checkpoint_context = Some(context);
        Ok(())
    }

    /// Creates a [`GroupCommitBuffer`] resuming an in-flight turn from a [`DurableGenerationCheckpoint`].
    #[must_use]
    pub fn resume_from_checkpoint(
        conv_id: ConversationId,
        turn_id: TurnId,
        store: Arc<dyn ConversationStore>,
        context: CheckpointContext,
        checkpoint: &DurableGenerationCheckpoint,
    ) -> Self {
        Self {
            conv_id,
            turn_id,
            store,
            checkpoint_context: Some(context),
            all_accumulated_tokens: checkpoint.partial_token_ids.clone(),
            all_accumulated_assistant_text: checkpoint.partial_assistant_text.clone(),
            all_accumulated_thinking_text: checkpoint.partial_thinking_text.clone(),
            last_checkpoint_tokens: checkpoint.committed_token_count,
            pending_assistant_tokens: Vec::new(),
            pending_assistant_text: String::new(),
            pending_thinking_tokens: Vec::new(),
            pending_thinking_text: String::new(),
            first_buffered_at: None,
            max_latency: GROUP_COMMIT_MAX_LATENCY,
            next_seq: checkpoint.committed_token_count as u64,
            flushed_events_count: 0,
            flushed_tokens_count: 0,
            is_committed: false,
        }
    }

    /// Accesses the checkpoint context, if checkpointing is enabled.
    #[must_use]
    pub const fn checkpoint_context(&self) -> Option<&CheckpointContext> {
        self.checkpoint_context.as_ref()
    }

    /// Returns the configured checkpoint stride in tokens (falling back to [`CHECKPOINT_STRIDE`] if unset or `0`).
    #[must_use]
    pub const fn checkpoint_stride(&self) -> usize {
        match &self.checkpoint_context {
            Some(ctx) if ctx.stride > 0 => ctx.stride,
            _ => CHECKPOINT_STRIDE,
        }
    }

    /// Returns the number of tokens written in the most recent checkpoint.
    #[must_use]
    pub const fn last_checkpoint_tokens(&self) -> usize {
        self.last_checkpoint_tokens
    }

    /// Returns all accumulated token IDs pushed to this buffer so far.
    #[must_use]
    pub fn accumulated_tokens(&self) -> &[u32] {
        &self.all_accumulated_tokens
    }

    /// Accesses the associated conversation ID.
    #[must_use]
    pub const fn conversation_id(&self) -> &ConversationId {
        &self.conv_id
    }

    /// Accesses the associated turn ID.
    #[must_use]
    pub const fn turn_id(&self) -> &TurnId {
        &self.turn_id
    }

    /// Returns the number of buffered tokens not yet flushed.
    #[must_use]
    pub const fn buffered_tokens_count(&self) -> usize {
        let assistant = if self.pending_assistant_tokens.is_empty()
            && !self.pending_assistant_text.is_empty()
        {
            1
        } else {
            self.pending_assistant_tokens.len()
        };
        let thinking =
            if self.pending_thinking_tokens.is_empty() && !self.pending_thinking_text.is_empty() {
                1
            } else {
                self.pending_thinking_tokens.len()
            };
        assistant.saturating_add(thinking)
    }

    /// Returns total tokens flushed to the store so far.
    #[must_use]
    pub const fn flushed_tokens_count(&self) -> usize {
        self.flushed_tokens_count
    }

    /// Returns total events flushed to the store so far.
    #[must_use]
    pub const fn flushed_events_count(&self) -> usize {
        self.flushed_events_count
    }

    /// Returns whether this buffer has already been committed.
    #[must_use]
    pub const fn is_committed(&self) -> bool {
        self.is_committed
    }

    /// Overrides the time-based flush cadence for this buffer.
    #[must_use]
    pub const fn with_max_latency(mut self, max_latency: Duration) -> Self {
        self.max_latency = max_latency;
        self
    }

    /// Checks whether elapsed time since first buffered chunk exceeds this buffer's max latency.
    #[must_use]
    pub fn is_latency_due(&self) -> bool {
        self.first_buffered_at
            .is_some_and(|t| t.elapsed() >= self.max_latency)
    }

    /// Pushes an assistant delta chunk. Flushes to store if threshold or latency is reached.
    ///
    /// # Errors
    /// Returns [`ChatError`] if appending flushed events to the underlying store fails.
    pub async fn push_assistant_chunk(
        &mut self,
        token_ids: Vec<u32>,
        text: impl Into<String>,
    ) -> Result<PushResult, ChatError> {
        let text = text.into();
        if self.first_buffered_at.is_none() {
            self.first_buffered_at = Some(Instant::now());
        }

        self.all_accumulated_tokens.extend(&token_ids);
        self.all_accumulated_assistant_text.push_str(&text);

        self.pending_assistant_tokens.extend(token_ids);
        self.pending_assistant_text.push_str(&text);

        if self.buffered_tokens_count() >= GROUP_COMMIT_TOKEN_THRESHOLD || self.is_latency_due() {
            let (events_written, tokens_flushed) = self.flush_pending().await?;
            Ok(PushResult::Flushed {
                events_written,
                tokens_flushed,
            })
        } else {
            self.maybe_write_generation_checkpoint().await?;
            Ok(PushResult::Buffered)
        }
    }

    /// Pushes a thinking delta chunk. Flushes to store if threshold or latency is reached.
    ///
    /// # Errors
    /// Returns [`ChatError`] if appending flushed events to the underlying store fails.
    pub async fn push_thinking_chunk(
        &mut self,
        token_ids: Vec<u32>,
        text: impl Into<String>,
    ) -> Result<PushResult, ChatError> {
        let text = text.into();
        if self.first_buffered_at.is_none() {
            self.first_buffered_at = Some(Instant::now());
        }

        self.all_accumulated_tokens.extend(&token_ids);
        self.all_accumulated_thinking_text.push_str(&text);

        self.pending_thinking_tokens.extend(token_ids);
        self.pending_thinking_text.push_str(&text);

        if self.buffered_tokens_count() >= GROUP_COMMIT_TOKEN_THRESHOLD || self.is_latency_due() {
            let (events_written, tokens_flushed) = self.flush_pending().await?;
            Ok(PushResult::Flushed {
                events_written,
                tokens_flushed,
            })
        } else {
            self.maybe_write_generation_checkpoint().await?;
            Ok(PushResult::Buffered)
        }
    }

    /// Flushes buffered deltas if latency timer has expired or threshold is reached.
    ///
    /// # Errors
    /// Returns [`ChatError`] if appending flushed events to the underlying store fails.
    pub async fn flush_if_due(&mut self) -> Result<bool, ChatError> {
        if self.buffered_tokens_count() > 0
            && (self.buffered_tokens_count() >= GROUP_COMMIT_TOKEN_THRESHOLD
                || self.is_latency_due())
        {
            self.flush_pending().await?;
            Ok(true)
        } else {
            Ok(false)
        }
    }

    /// Unconditionally flushes all pending deltas to the persistent store.
    ///
    /// # Errors
    /// Returns [`ChatError`] if appending flushed events to the underlying store fails.
    pub async fn flush_all(&mut self) -> Result<usize, ChatError> {
        if self.buffered_tokens_count() == 0 {
            return Ok(0);
        }
        let (events_written, _) = self.flush_pending().await?;
        Ok(events_written)
    }

    /// Returns the [`EventId`] of the most recently flushed delta event in this turn, if any.
    #[must_use]
    pub fn last_flushed_event_id(&self) -> Option<EventId> {
        if self.flushed_events_count == 0 || self.next_seq == 0 {
            None
        } else {
            Some(EventId::new(format!(
                "{EVENT_ID_PREFIX_DELTA}{}_{}",
                self.turn_id,
                self.next_seq.saturating_sub(1)
            )))
        }
    }

    /// Commits the turn: flushes remaining deltas, collapses deltas for this turn in the store
    /// into consolidated records, appends [`ChatEvent::TurnCommitted`], applies the commit event
    /// to `tree`, and saves the updated snapshot.
    ///
    /// # Errors
    /// Returns [`ChatError`] if flushing, compaction, or saving the tree snapshot fails.
    pub async fn commit_turn(
        &mut self,
        tree: &mut ConversationTree,
    ) -> Result<CompactionSummary, ChatError> {
        if self.is_committed {
            return Err(ChatError::Internal {
                details: format!("turn {} has already been committed", self.turn_id),
            });
        }

        let flushed = self.flush_all().await?;
        tracing::trace!("Flushed {flushed} deltas on commit");
        let summary =
            compact_turn_deltas(self.store.as_ref(), &self.conv_id, &self.turn_id).await?;

        let needs_materialization = match tree.path_to_cursor().last() {
            Some(node) => {
                node.message.role != flm_agent::Role::Assistant
                    || (node.content_text().is_empty() && node.reasoning_text().is_empty())
            }
            None => true,
        };
        if needs_materialization {
            let events = self.store.load_events(&self.conv_id).await?;
            materialize_tree_from_events(tree, &events)?;
        }

        let commit_ev = ChatEvent::TurnCommitted {
            turn_id: self.turn_id.clone(),
        };
        tree.apply_event_to_active_message(&commit_ev)?;
        let commit_record_id = EventId::new(format!("{EVENT_ID_PREFIX_COMMITTED}{}", self.turn_id));
        tree.last_applied_event_id = Some(commit_record_id);

        self.store.save_snapshot(&self.conv_id, tree).await?;

        if self.checkpoint_context.is_some() {
            self.store.delete_checkpoint(self.turn_id.as_str()).await?;
            let mut session: SessionState = self
                .store
                .get_session_state()
                .await?
                .unwrap_or_else(SessionState::default);
            let had_snapshot = session.radix_kv_snapshots.contains_key(&self.turn_id);
            session
                .radix_kv_snapshots
                .retain(|id, _| id != &self.turn_id);
            let removed_in_flight = session.remove_in_flight(&self.turn_id);
            if removed_in_flight || had_snapshot {
                self.store.put_session_state(&session).await?;
            }
        }

        self.is_committed = true;
        Ok(summary)
    }

    async fn flush_pending(&mut self) -> Result<(usize, usize), ChatError> {
        let mut records = Vec::new();
        let mut flushed_tokens: usize = 0;
        let now = current_timestamp_secs();

        if !self.pending_thinking_tokens.is_empty() || !self.pending_thinking_text.is_empty() {
            let token_ids = std::mem::take(&mut self.pending_thinking_tokens);
            let text = std::mem::take(&mut self.pending_thinking_text);
            let tokens_count = if token_ids.is_empty() {
                1
            } else {
                token_ids.len()
            };
            flushed_tokens = flushed_tokens.saturating_add(tokens_count);
            let seq = self.next_seq;
            self.next_seq = self.next_seq.saturating_add(1);
            let event = ChatEvent::ThinkingDelta {
                turn_id: self.turn_id.clone(),
                seq,
                token_ids,
                text,
            };
            records.push(ChatEventRecord {
                id: EventId::new(format!("{EVENT_ID_PREFIX_DELTA}{}_{seq}", self.turn_id)),
                conversation_id: self.conv_id.clone(),
                turn_id: Some(turn_id_clone(&self.turn_id)),
                timestamp: now,
                event,
            });
        }

        if !self.pending_assistant_tokens.is_empty() || !self.pending_assistant_text.is_empty() {
            let token_ids = std::mem::take(&mut self.pending_assistant_tokens);
            let text = std::mem::take(&mut self.pending_assistant_text);
            let tokens_count = if token_ids.is_empty() {
                1
            } else {
                token_ids.len()
            };
            flushed_tokens = flushed_tokens.saturating_add(tokens_count);
            let seq = self.next_seq;
            self.next_seq = self.next_seq.saturating_add(1);
            let event = ChatEvent::AssistantDelta {
                turn_id: self.turn_id.clone(),
                seq,
                token_ids,
                text,
            };
            records.push(ChatEventRecord {
                id: EventId::new(format!("{EVENT_ID_PREFIX_DELTA}{}_{seq}", self.turn_id)),
                conversation_id: self.conv_id.clone(),
                turn_id: Some(turn_id_clone(&self.turn_id)),
                timestamp: now,
                event,
            });
        }

        self.first_buffered_at = None;
        let events_count = records.len();
        let next_ckpt = self.prepare_due_generation_checkpoint()?;
        if !records.is_empty() || next_ckpt.is_some() {
            let ckpt_arg = next_ckpt
                .as_ref()
                .map(|(_, cp)| (self.turn_id.as_str(), cp));
            self.store
                .append_events_and_checkpoint(&self.conv_id, &records, ckpt_arg)
                .await?;
            if !records.is_empty() {
                self.flushed_events_count = self.flushed_events_count.saturating_add(events_count);
                self.flushed_tokens_count =
                    self.flushed_tokens_count.saturating_add(flushed_tokens);
            }
            if let Some((aligned_tokens, _)) = next_ckpt {
                self.last_checkpoint_tokens = aligned_tokens;
            }
        }
        Ok((events_count, flushed_tokens))
    }

    fn prepare_due_generation_checkpoint(
        &mut self,
    ) -> Result<Option<(usize, DurableGenerationCheckpoint)>, ChatError> {
        let Some(ref mut context) = self.checkpoint_context else {
            return Ok(None);
        };
        let stride = if context.stride == 0 {
            flm_config::SessionConfig::default().checkpoint_stride
        } else {
            context.stride
        };
        let total_tokens = self.all_accumulated_tokens.len();
        let aligned_tokens = total_tokens.saturating_sub(total_tokens % stride.max(1));

        if aligned_tokens <= self.last_checkpoint_tokens {
            return Ok(None);
        }
        let mut rng = RomuDuoJrRand::with_seed(context.rng_seed_state);
        let next_seed = rng.next();
        context.rng_seed_state = next_seed;

        let partial_token_ids = self
            .all_accumulated_tokens
            .get(..aligned_tokens)
            .ok_or_else(|| ChatError::Internal {
                details: format!(
                    "aligned_tokens ({aligned_tokens}) exceeds accumulated tokens ({total_tokens})"
                ),
            })?
            .to_vec();
        let now_ms =
            u64::try_from(current_timestamp_millis().min(u128::from(u64::MAX))).map_err(|err| {
                ChatError::Internal {
                    details: format!("timestamp overflow: {err}"),
                }
            })?;

        let radix_snapshot = context.radix_kv_snapshot_id.clone();
        Ok(Some((
            aligned_tokens,
            DurableGenerationCheckpoint {
                run_id: context.run_id.clone(),
                trajectory_id: self.conv_id.as_str().to_owned(),
                turn_index: context.turn_index,
                model_id: context.model_id.clone(),
                committed_token_count: aligned_tokens,
                partial_assistant_text: self.all_accumulated_assistant_text.clone(),
                partial_thinking_text: self.all_accumulated_thinking_text.clone(),
                radix_kv_snapshot_id: radix_snapshot,
                rng_seed_state: next_seed,
                partial_token_ids,
                checkpointed_at_ms: now_ms,
            },
        )))
    }

    async fn maybe_write_generation_checkpoint(&mut self) -> Result<(), ChatError> {
        if let Some((aligned_tokens, checkpoint)) = self.prepare_due_generation_checkpoint()? {
            self.store
                .put_checkpoint(self.turn_id.as_str(), &checkpoint)
                .await?;
            self.last_checkpoint_tokens = aligned_tokens;
        }
        Ok(())
    }
}

fn turn_id_clone(turn_id: &TurnId) -> TurnId {
    turn_id.clone()
}

struct TurnCompactionAccumulator {
    new_events: Vec<ChatEventRecord>,
    deltas_before: usize,
    combined_thinking_tokens: Vec<u32>,
    combined_thinking_text: String,
    combined_assistant_tokens: Vec<u32>,
    combined_assistant_text: String,
    first_delta_timestamp: Option<u64>,
    thinking_insertion_index: Option<usize>,
    assistant_insertion_index: Option<usize>,
    turn_end_index: Option<usize>,
    already_committed: bool,
}

fn accumulate_events_for_compaction(
    existing_events: Vec<ChatEventRecord>,
    turn_id: &TurnId,
) -> TurnCompactionAccumulator {
    let mut acc = TurnCompactionAccumulator {
        new_events: Vec::with_capacity(existing_events.len()),
        deltas_before: 0,
        combined_thinking_tokens: Vec::new(),
        combined_thinking_text: String::new(),
        combined_assistant_tokens: Vec::new(),
        combined_assistant_text: String::new(),
        first_delta_timestamp: None,
        thinking_insertion_index: None,
        assistant_insertion_index: None,
        turn_end_index: None,
        already_committed: false,
    };
    let mut in_target_turn = false;

    for record in existing_events {
        match &record.event {
            ChatEvent::ThinkingDelta {
                turn_id: t,
                token_ids,
                text,
                ..
            } if t == turn_id => {
                in_target_turn = true;
                acc.deltas_before = acc.deltas_before.saturating_add(1);
                acc.combined_thinking_tokens.extend_from_slice(token_ids);
                acc.combined_thinking_text.push_str(text);
                if acc.first_delta_timestamp.is_none() {
                    acc.first_delta_timestamp = Some(record.timestamp);
                }
                if acc.thinking_insertion_index.is_none() {
                    acc.thinking_insertion_index = Some(acc.new_events.len());
                }
                acc.turn_end_index = Some(acc.new_events.len());
            }
            ChatEvent::AssistantDelta {
                turn_id: t,
                token_ids,
                text,
                ..
            } if t == turn_id => {
                in_target_turn = true;
                acc.deltas_before = acc.deltas_before.saturating_add(1);
                acc.combined_assistant_tokens.extend_from_slice(token_ids);
                acc.combined_assistant_text.push_str(text);
                if acc.first_delta_timestamp.is_none() {
                    acc.first_delta_timestamp = Some(record.timestamp);
                }
                if acc.assistant_insertion_index.is_none() {
                    acc.assistant_insertion_index = Some(acc.new_events.len());
                }
                acc.turn_end_index = Some(acc.new_events.len());
            }
            ChatEvent::TurnCommitted { turn_id: t } if t == turn_id => {
                in_target_turn = true;
                acc.already_committed = true;
                acc.turn_end_index = Some(acc.new_events.len());
            }
            other_ev => {
                match other_ev {
                    ChatEvent::TurnStarted { turn: t, .. }
                    | ChatEvent::Resumed { turn: t, .. }
                    | ChatEvent::ThinkingDelta { turn_id: t, .. }
                    | ChatEvent::AssistantDelta { turn_id: t, .. }
                    | ChatEvent::TurnCommitted { turn_id: t } => {
                        in_target_turn = t == turn_id;
                    }
                    _ => {
                        if let Some(ref rec_turn) = record.turn_id {
                            in_target_turn = rec_turn == turn_id;
                        }
                    }
                }
                acc.new_events.push(record);
                if in_target_turn {
                    acc.turn_end_index = Some(acc.new_events.len());
                }
            }
        }
    }
    acc
}

/// Compacts all delta events for a specific turn in the conversation's event log.
///
/// Replaces all individual [`ChatEvent::AssistantDelta`] and [`ChatEvent::ThinkingDelta`] records
/// for `turn_id` with consolidated records at their turn positions and a trailing [`ChatEvent::TurnCommitted`].
///
/// # Errors
/// Returns [`ChatError`] if reading from or replacing events in `store` fails.
pub async fn compact_turn_deltas(
    store: &dyn ConversationStore,
    conv_id: &ConversationId,
    turn_id: &TurnId,
) -> Result<CompactionSummary, ChatError> {
    let existing_events = store.load_events(conv_id).await?;
    let mut acc = accumulate_events_for_compaction(existing_events, turn_id);
    let timestamp = acc
        .first_delta_timestamp
        .unwrap_or_else(current_timestamp_secs);
    let total_assistant_tokens = acc.combined_assistant_tokens.len();
    let total_thinking_tokens = acc.combined_thinking_tokens.len();
    let mut deltas_after: usize = 0;

    if !acc.combined_thinking_tokens.is_empty() || !acc.combined_thinking_text.is_empty() {
        let thinking_record = ChatEventRecord {
            id: EventId::new(format!("{EVENT_ID_PREFIX_THINKING}{turn_id}")),
            conversation_id: conv_id.clone(),
            turn_id: Some(turn_id.clone()),
            timestamp,
            event: ChatEvent::ThinkingDelta {
                turn_id: turn_id.clone(),
                seq: 0,
                token_ids: acc.combined_thinking_tokens,
                text: acc.combined_thinking_text,
            },
        };
        let t_idx = acc
            .thinking_insertion_index
            .unwrap_or(acc.new_events.len())
            .min(acc.new_events.len());
        acc.new_events.insert(t_idx, thinking_record);
        deltas_after = deltas_after.saturating_add(1);
        if let Some(ref mut a_idx) = acc.assistant_insertion_index
            && *a_idx >= t_idx
        {
            *a_idx = a_idx.saturating_add(1);
        }
        if let Some(ref mut end_idx) = acc.turn_end_index
            && *end_idx >= t_idx
        {
            *end_idx = end_idx.saturating_add(1);
        }
    }

    if !acc.combined_assistant_tokens.is_empty() || !acc.combined_assistant_text.is_empty() {
        let assistant_record = ChatEventRecord {
            id: EventId::new(format!("{EVENT_ID_PREFIX_ASSISTANT}{turn_id}")),
            conversation_id: conv_id.clone(),
            turn_id: Some(turn_id.clone()),
            timestamp,
            event: ChatEvent::AssistantDelta {
                turn_id: turn_id.clone(),
                seq: 0,
                token_ids: acc.combined_assistant_tokens,
                text: acc.combined_assistant_text,
            },
        };
        let a_idx = acc
            .assistant_insertion_index
            .unwrap_or(acc.new_events.len())
            .min(acc.new_events.len());
        acc.new_events.insert(a_idx, assistant_record);
        deltas_after = deltas_after.saturating_add(1);
        if let Some(ref mut end_idx) = acc.turn_end_index
            && *end_idx >= a_idx
        {
            *end_idx = end_idx.saturating_add(1);
        }
    }

    if !acc.already_committed {
        let commit_record = ChatEventRecord {
            id: EventId::new(format!("{EVENT_ID_PREFIX_COMMITTED}{turn_id}")),
            conversation_id: conv_id.clone(),
            turn_id: Some(turn_id.clone()),
            timestamp,
            event: ChatEvent::TurnCommitted {
                turn_id: turn_id.clone(),
            },
        };
        let end_idx = acc
            .turn_end_index
            .unwrap_or(acc.new_events.len())
            .min(acc.new_events.len());
        acc.new_events.insert(end_idx, commit_record);
        deltas_after = deltas_after.saturating_add(1);
    }

    store.replace_events(conv_id, &acc.new_events).await?;

    Ok(CompactionSummary {
        deltas_before: acc.deltas_before,
        deltas_after,
        total_assistant_tokens,
        total_thinking_tokens,
        committed_turn_id: turn_id.clone(),
    })
}

/// Replays trailing events from `events` onto `tree`, skipping any events up to and including
/// `tree.last_applied_event_id`.
///
/// # Errors
/// Returns [`ChatError`] if applying any unapplied event fails.
pub fn materialize_tree_from_events(
    tree: &mut ConversationTree,
    events: &[ChatEventRecord],
) -> Result<(), ChatError> {
    let mut skipping = tree
        .last_applied_event_id
        .as_ref()
        .is_some_and(|last_id| events.iter().any(|r| r.id == *last_id));
    let orig_updated_at = tree.updated_at;
    let mut latest_event_ts = orig_updated_at;
    for record in events {
        if skipping {
            if let Some(last_id) = &tree.last_applied_event_id
                && record.id == *last_id
            {
                skipping = false;
            }
            continue;
        }

        if let Err(apply_err) = tree.apply_event_to_active_message(&record.event) {
            tracing::warn!(
                "failed to apply event {:?} during materialization: {apply_err}",
                record.event
            );
        }
        if record.timestamp > 0 {
            latest_event_ts = latest_event_ts.max(record.timestamp);
        }
        tree.last_applied_event_id = Some(record.id.clone());
    }
    tree.updated_at = latest_event_ts;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        store::InMemoryConversationStore,
        types::{MessageId, PresetId, ToolCallId, ToolName},
    };

    #[tokio::test]
    async fn test_compact_turn_deltas_preserves_mid_turn_tool_order_and_places_committed_at_end() {
        let store = Arc::new(InMemoryConversationStore::new());
        let conv_id = ConversationId::new("conv_mid_tool");
        let turn_id = TurnId::new("turn_mid_1");
        let msg_id = MessageId::new("msg_mid_1");

        let mut tree = ConversationTree::new(conv_id.clone(), PresetId::new("default"));
        let _u = tree
            .append_user_message("run tool".to_owned(), Vec::new())
            .expect("user msg");
        store.save_snapshot(&conv_id, &tree).await.expect("save");

        let events = vec![
            ChatEventRecord {
                id: EventId::new("evt_start"),
                conversation_id: conv_id.clone(),
                turn_id: Some(turn_id.clone()),
                timestamp: 100,
                event: ChatEvent::TurnStarted {
                    turn: turn_id.clone(),
                    message: msg_id.clone(),
                },
            },
            ChatEventRecord {
                id: EventId::new("evt_turn_mid_1_0"),
                conversation_id: conv_id.clone(),
                turn_id: Some(turn_id.clone()),
                timestamp: 101,
                event: ChatEvent::ThinkingDelta {
                    turn_id: turn_id.clone(),
                    seq: 0,
                    token_ids: vec![1, 2],
                    text: "plan ".to_owned(),
                },
            },
            ChatEventRecord {
                id: EventId::new("evt_turn_mid_1_1"),
                conversation_id: conv_id.clone(),
                turn_id: Some(turn_id.clone()),
                timestamp: 102,
                event: ChatEvent::ThinkingDelta {
                    turn_id: turn_id.clone(),
                    seq: 1,
                    token_ids: vec![3],
                    text: "now".to_owned(),
                },
            },
            ChatEventRecord {
                id: EventId::new("evt_tool_call"),
                conversation_id: conv_id.clone(),
                turn_id: Some(turn_id.clone()),
                timestamp: 103,
                event: ChatEvent::ToolCall {
                    id: ToolCallId::new("tc_1"),
                    name: ToolName::new("shell"),
                    args_delta: r#"{"cmd":"pwd"}"#.to_owned(),
                },
            },
            ChatEventRecord {
                id: EventId::new("evt_tool_result"),
                conversation_id: conv_id.clone(),
                turn_id: Some(turn_id.clone()),
                timestamp: 104,
                event: ChatEvent::ToolResult {
                    id: ToolCallId::new("tc_1"),
                    ok: true,
                    preview: "/workspace".to_owned(),
                    duration: Duration::from_millis(5),
                },
            },
            ChatEventRecord {
                id: EventId::new("evt_turn_mid_1_2"),
                conversation_id: conv_id.clone(),
                turn_id: Some(turn_id.clone()),
                timestamp: 105,
                event: ChatEvent::AssistantDelta {
                    turn_id: turn_id.clone(),
                    seq: 2,
                    token_ids: vec![10, 11],
                    text: "Done: ".to_owned(),
                },
            },
            ChatEventRecord {
                id: EventId::new("evt_turn_mid_1_3"),
                conversation_id: conv_id.clone(),
                turn_id: Some(turn_id.clone()),
                timestamp: 106,
                event: ChatEvent::AssistantDelta {
                    turn_id: turn_id.clone(),
                    seq: 3,
                    token_ids: vec![12],
                    text: "/workspace".to_owned(),
                },
            },
        ];
        store
            .append_events(&conv_id, &events)
            .await
            .expect("append");

        let summary = compact_turn_deltas(store.as_ref(), &conv_id, &turn_id)
            .await
            .expect("compact");
        assert_eq!(summary.deltas_before, 4);
        assert_eq!(summary.deltas_after, 3);

        let compacted = store.load_events(&conv_id).await.expect("load");
        let ids: Vec<&str> = compacted.iter().map(|r| r.id.as_str()).collect();
        assert_eq!(
            ids,
            vec![
                "evt_start",
                "compacted_thinking_turn_mid_1",
                "evt_tool_call",
                "evt_tool_result",
                "compacted_assistant_turn_mid_1",
                "committed_turn_mid_1",
            ]
        );

        // Simulate a tree whose last_applied_event_id points to a pre-compaction event ID
        // that no longer exists in `compacted`.
        tree.last_applied_event_id = Some(EventId::new("evt_turn_mid_1_0"));
        materialize_tree_from_events(&mut tree, &compacted).expect("materialize after compaction");
        let node = tree.nodes.get(&msg_id).expect("assistant node");
        assert_eq!(node.reasoning_text(), "plan now");
        assert_eq!(node.content_text(), "Done: /workspace");
        assert_eq!(
            tree.last_applied_event_id,
            Some(EventId::new("committed_turn_mid_1"))
        );
    }
}
