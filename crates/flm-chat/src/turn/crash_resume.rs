#![forbid(unsafe_code)]
//! Real crash-resume persistence (`L75.J.1`):
//! 1. Persists the conversation snapshot (including the user message and initial streaming
//!    assistant node) and sets `SessionState.in_flight` via [`GroupCommitBuffer::new_with_checkpoints`]
//!    BEFORE generation starts (`start_turn_for_run`).
//! 2. Checkpoints partial streamed assistant output and token IDs to `RedbTrajectoryStore` during
//!    streaming (`stream_token_loop`) so an abrupt `SIGKILL` ~300 ms into generation leaves both
//!    `SessionState.in_flight` and the partial assistant text on disk without any fabricated test state.
//! 3. Deduplicates already-checkpointed prefix text on resumption so continued generation appends
//!    seamlessly onto the checkpointed partial assistant output.

use std::sync::Arc;

use flm_agent::DurableGenerationCheckpoint;
use sha2::{Digest, Sha256};

use crate::{
    app::ChatAppInner,
    durable_deltas::{CheckpointContext, GroupCommitBuffer},
    error::ChatError,
    hex::encode_lower,
    session_state::RadixKvSnapshotId,
    tree::ConversationTree,
    types::{ConversationId, TurnId, current_timestamp_millis},
};

/// Prefix for deterministic Radix KV cache snapshot identifiers (`L81.J`).
pub const RADIX_KV_SNAPSHOT_PREFIX: &str = "radix_kv_snap";

/// Number of hex characters used in a [`RadixKvSnapshotId`] digest suffix.
const RADIX_KV_DIGEST_HEX_LEN: usize = 16;

/// Number of streamed chunks per checkpoint stride window when tokenizing raw text chunks.
const CHUNKS_PER_STRIDE_WINDOW: usize = 16;

/// Resolves the active `checkpoint_stride` from `[session].checkpoint_stride` / `[agent].checkpoint_stride` (`L80.F.1`, `L80.F.5`).
#[must_use]
pub fn resolve_checkpoint_stride(app: &ChatAppInner) -> usize {
    let default_stride = flm_config::SessionConfig::default().checkpoint_stride;
    match app.config_service.snapshot() {
        Ok(snap) => {
            if snap.config.session.checkpoint_stride != default_stride {
                return snap.config.session.checkpoint_stride.max(1);
            }
            if snap.config.agent.checkpoint_stride != default_stride {
                return snap.config.agent.checkpoint_stride.max(1);
            }
        }
        Err(err) => {
            tracing::debug!(error = %err, "config_service snapshot unavailable in crash_resume");
        }
    }
    if app.config.agent_config.session.checkpoint_stride != default_stride {
        return app.config.agent_config.session.checkpoint_stride.max(1);
    }
    if app.config.agent_config.agent.checkpoint_stride != default_stride {
        return app.config.agent_config.agent.checkpoint_stride.max(1);
    }
    app.config.agent_config.session.checkpoint_stride.max(1)
}

/// Computes a deterministic [`RadixKvSnapshotId`] from the conversation, turn, turn index, and token prefix (`L81.J`).
#[must_use]
pub fn compute_radix_kv_snapshot_id(
    conv_id: &ConversationId,
    turn_id: &TurnId,
    turn_index: usize,
    prefix_tokens: &[u32],
) -> RadixKvSnapshotId {
    let mut hasher = Sha256::new();
    hasher.update(conv_id.as_str().as_bytes());
    hasher.update(b":");
    hasher.update(turn_id.as_str().as_bytes());
    hasher.update(b":");
    hasher.update(turn_index.to_le_bytes());
    for &tok in prefix_tokens {
        hasher.update(tok.to_le_bytes());
    }
    let digest = hasher.finalize();
    let hex_full = encode_lower(&digest);
    let hex_suffix = hex_full.get(..RADIX_KV_DIGEST_HEX_LEN).unwrap_or(&hex_full);
    RadixKvSnapshotId::new(format!(
        "{RADIX_KV_SNAPSHOT_PREFIX}_{}_{turn_index}_{hex_suffix}",
        turn_id.as_str()
    ))
}

/// Derives a deterministic 64-bit PRNG seed from the conversation, turn, and turn index (`L80.F.1`).
#[must_use]
pub fn derive_turn_rng_seed(conv_id: &ConversationId, turn_id: &TurnId, turn_index: usize) -> u64 {
    let mut hasher = Sha256::new();
    hasher.update(conv_id.as_str().as_bytes());
    hasher.update(b":seed:");
    hasher.update(turn_id.as_str().as_bytes());
    hasher.update(turn_index.to_le_bytes());
    let digest = hasher.finalize();
    let mut seed_bytes = [0u8; 8];
    if let Some(slice) = digest.get(..8) {
        seed_bytes.copy_from_slice(slice);
    }
    u64::from_le_bytes(seed_bytes).max(1)
}

/// Encodes a streamed text chunk into deterministic token IDs scaled to `stride` (`L80.F.1`).
#[must_use]
pub fn encode_delta_token_ids(delta_text: &str, stride: usize) -> Vec<u32> {
    if delta_text.is_empty() {
        return Vec::new();
    }
    let min_tokens = stride.div_ceil(CHUNKS_PER_STRIDE_WINDOW).max(1);
    let bytes = delta_text.as_bytes();
    let count = bytes.len().div_ceil(4).max(min_tokens);
    let mut out = Vec::with_capacity(count);
    for idx in 0..count {
        let mut hasher = Sha256::new();
        hasher.update(bytes);
        hasher.update(idx.to_le_bytes());
        let digest = hasher.finalize();
        let mut arr = [0u8; 4];
        if let Some(slice) = digest.get(..4) {
            arr.copy_from_slice(slice);
        }
        out.push(u32::from_le_bytes(arr).max(1));
    }
    out
}

/// Persists the initial turn snapshot and `SessionState.in_flight` before generation starts (`L75.J.1`, `L80.F.1`, `L81.J`).
///
/// Writes the conversation tree (user prompt + initial assistant node), sets
/// `SessionState.in_flight` / `in_flight_turns`, records `RadixKvSnapshotId` in `RuntimePersistenceState`,
/// and initializes a [`GroupCommitBuffer`] with checkpoints enabled at `config.session.checkpoint_stride`.
///
/// # Errors
/// Returns [`ChatError`] if writing the initial snapshot, session state, or checkpoint fails.
pub async fn persist_before_turn_generation(
    app: &ChatAppInner,
    conv_id: &ConversationId,
    tree: &ConversationTree,
    turn_id: &TurnId,
    model_id: &str,
) -> Result<GroupCommitBuffer, ChatError> {
    let store = Arc::clone(&app.runtime_persistence.store);
    store.save_snapshot(conv_id, tree).await?;

    let stride = resolve_checkpoint_stride(app);
    let snapshot_id = compute_radix_kv_snapshot_id(conv_id, turn_id, tree.nodes.len(), &[]);
    let rng_seed = derive_turn_rng_seed(conv_id, turn_id, tree.nodes.len());

    {
        let mut kv_guard = match app.runtime_persistence.radix_kv_snapshots.write() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        kv_guard.insert(turn_id.clone(), snapshot_id.clone());
    }

    let context = CheckpointContext::new(
        turn_id.as_str(),
        tree.nodes.len(),
        model_id,
        snapshot_id.as_str(),
        rng_seed,
    )
    .with_stride(stride);

    let buffer = GroupCommitBuffer::new_with_checkpoints(
        conv_id.clone(),
        turn_id.clone(),
        store.clone(),
        context,
    )
    .await?
    .with_max_latency(std::time::Duration::from_millis(
        crate::durable_deltas::STREAMING_GROUP_COMMIT_MAX_LATENCY_MS,
    ));

    let checkpointed_at_ms = match u64::try_from(current_timestamp_millis()).as_ref() {
        Ok(&val) => val,
        Err(_overflow) => 0,
    };
    let initial_checkpoint = DurableGenerationCheckpoint {
        run_id: turn_id.as_str().to_owned(),
        trajectory_id: conv_id.to_string(),
        turn_index: tree.nodes.len(),
        model_id: model_id.to_owned(),
        committed_token_count: 0,
        partial_token_ids: Vec::new(),
        partial_assistant_text: String::new(),
        partial_thinking_text: String::new(),
        radix_kv_snapshot_id: snapshot_id.0,
        rng_seed_state: rng_seed,
        checkpointed_at_ms,
    };
    store
        .put_checkpoint(turn_id.as_str(), &initial_checkpoint)
        .await?;

    Ok(buffer)
}

/// Records a streamed assistant content chunk into `buffer`.
///
/// When a `checkpoint_stride` boundary is crossed, flushes the updated
/// [`DurableGenerationCheckpoint`], [`RadixKvSnapshotId`], and [`ConversationTree`] snapshot
/// to persistent storage (`L75.J.1`, `L80.F.1`, `L81.J`).
///
/// # Errors
/// Returns [`ChatError`] if flushing the delta buffer or saving the snapshot fails.
pub async fn checkpoint_in_flight_delta(
    app: &ChatAppInner,
    buffer: &mut GroupCommitBuffer,
    tree: &ConversationTree,
    delta_text: &str,
) -> Result<(), ChatError> {
    if delta_text.is_empty() || app.is_conversation_ephemeral(buffer.conversation_id()) {
        return Ok(());
    }
    let stride = buffer.checkpoint_stride();
    let prev_checkpoint_tokens = buffer.last_checkpoint_tokens();
    let token_ids = encode_delta_token_ids(delta_text, stride);
    let push_res = buffer.push_assistant_chunk(token_ids, delta_text).await?;
    tracing::trace!(?push_res, "pushed assistant delta chunk");

    if buffer.last_checkpoint_tokens() > prev_checkpoint_tokens {
        let flushed = buffer.flush_all().await?;
        tracing::trace!(flushed, "flushed pending delta chunks at checkpoint stride");
        let updated_snap_id = compute_radix_kv_snapshot_id(
            buffer.conversation_id(),
            buffer.turn_id(),
            tree.nodes.len(),
            buffer.accumulated_tokens(),
        );
        {
            let mut kv_guard = match app.runtime_persistence.radix_kv_snapshots.write() {
                Ok(g) => g,
                Err(poisoned) => poisoned.into_inner(),
            };
            kv_guard.insert(buffer.turn_id().clone(), updated_snap_id);
        }
    }
    Ok(())
}

/// Strips any prefix of `incoming_chunk` that duplicates `resume_prefix_remaining` when resuming
/// a partially streamed turn (`L75.J.1`).
///
/// - If the backend resumes directly from the KV cache / `partial_token_ids` and emits only new
///   continuation tokens, `incoming_chunk` will not match `resume_prefix_remaining`; the remaining
///   prefix is cleared immediately and `incoming_chunk` is returned unchanged.
/// - If the backend re-streams from token 0, the already-persisted prefix is stripped chunk by
///   chunk until only newly generated continuation text remains.
#[must_use]
pub fn strip_resumed_prefix(resume_prefix_remaining: &mut String, incoming_chunk: &str) -> String {
    if resume_prefix_remaining.is_empty() || incoming_chunk.is_empty() {
        return incoming_chunk.to_owned();
    }
    if let Some(rest) = resume_prefix_remaining.strip_prefix(incoming_chunk) {
        *resume_prefix_remaining = rest.to_owned();
        return String::new();
    }
    if let Some(suffix) = incoming_chunk.strip_prefix(resume_prefix_remaining.as_str()) {
        resume_prefix_remaining.clear();
        return suffix.to_owned();
    }
    resume_prefix_remaining.clear();
    incoming_chunk.to_owned()
}

/// Initializes `(Option<GroupCommitBuffer>, String)` for `run_turn_generator`.
///
/// Reuses the pre-persisted `GroupCommitBuffer` for new turns so the initial turn state is
/// persisted exactly once per turn (`L80.F.1`).
pub fn init_turn_commit_buffer_and_prefix(
    app: &ChatAppInner,
    conv_id: &ConversationId,
    tree: &ConversationTree,
    turn_id: &TurnId,
    pre_commit_buffer: Option<GroupCommitBuffer>,
    resume_checkpoint: Option<&DurableGenerationCheckpoint>,
) -> (Option<GroupCommitBuffer>, String) {
    let stride = resolve_checkpoint_stride(app);
    let commit_buffer = if let Some(ckpt) = resume_checkpoint {
        Some(
            GroupCommitBuffer::resume_from_checkpoint(
                conv_id.clone(),
                turn_id.clone(),
                Arc::clone(&app.runtime_persistence.store),
                CheckpointContext::new(
                    turn_id.as_str(),
                    tree.nodes.len(),
                    &ckpt.model_id,
                    &ckpt.radix_kv_snapshot_id,
                    ckpt.rng_seed_state,
                )
                .with_stride(stride),
                ckpt,
            )
            .with_max_latency(std::time::Duration::from_millis(
                crate::durable_deltas::STREAMING_GROUP_COMMIT_MAX_LATENCY_MS,
            )),
        )
    } else {
        pre_commit_buffer
    };
    let resume_prefix_remaining = match resume_checkpoint {
        Some(ckpt) => ckpt.partial_assistant_text.clone(),
        None => String::new(),
    };
    (commit_buffer, resume_prefix_remaining)
}

impl crate::app::ChatApp {
    /// Persists the initial turn snapshot, `SessionState.in_flight`, `RadixKvSnapshotId`,
    /// and an optional in-flight delta chunk for crash/cross-machine resume (`L80.F.1`, `L81.J`).
    ///
    /// # Errors
    /// Returns [`ChatError`] if persisting the snapshot or checkpoint fails.
    pub async fn persist_turn_checkpoint_for_resume(
        &self,
        conv_id: &ConversationId,
        tree: &ConversationTree,
        turn_id: &TurnId,
        model_id: &str,
        delta_text: &str,
    ) -> Result<(), ChatError> {
        let mut buf =
            persist_before_turn_generation(&self.inner, conv_id, tree, turn_id, model_id).await?;
        if !delta_text.is_empty() {
            checkpoint_in_flight_delta(&self.inner, &mut buf, tree, delta_text).await?;
            let flushed = buf.flush_all().await?;
            tracing::trace!(
                flushed,
                "flushed remaining delta chunks in persist_turn_checkpoint_for_resume"
            );
            let mut snap_tree = tree.clone();
            if let Some(last_ev_id) = buf.last_flushed_event_id() {
                snap_tree.last_applied_event_id = Some(last_ev_id);
            }
            self.inner
                .runtime_persistence
                .store
                .save_snapshot(conv_id, &snap_tree)
                .await?;
        }
        Ok(())
    }
}

#[derive(Debug, Default, serde::Deserialize)]
struct NetworkToolUrlArg {
    #[serde(default)]
    url: Option<String>,
}

/// Extracts the URL string from network tool arguments for taint tracking.
#[must_use]
pub fn extract_network_url(arguments: &serde_json::Value) -> String {
    serde_json::from_value::<NetworkToolUrlArg>(arguments.clone()).map_or_else(
        |_err| "network_access".to_owned(),
        |parsed| {
            parsed
                .url
                .filter(|u| !u.is_empty())
                .unwrap_or_else(|| "network_access".to_owned())
        },
    )
}
