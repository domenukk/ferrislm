//! UI and session state persistence (`docs/design/persistence_and_resume.md` §3.3).
//!
//! Stores active conversation, composer draft, backlog, overrides, and in-flight turn metadata
//! debounced across app reboots for seamless session restoration.

use flm_config::SessionExecutionMode;
use serde::{Deserialize, Serialize};

use crate::types::{ConversationId, TurnId};

/// Current schema version for [`crate::redb_store::RedbTrajectoryStore`] (`L75.J.2`).
pub const CURRENT_STORE_SCHEMA_VERSION: u32 = 1;

/// Key in `TABLE_META` storing the u32 schema version (`L75.J.2`).
pub const META_SCHEMA_VERSION_KEY: &str = "schema_version";

/// Legacy implicit schema version when `META_SCHEMA_VERSION_KEY` is absent (`v0`).
pub const LEGACY_V0_STORE_SCHEMA_VERSION: u32 = 0;

/// Default conversation ID placeholder used when deserializing partial/default records.
const DEFAULT_PERSISTED_CONV_ID: &str = "conv_default";

/// Default turn ID placeholder used when deserializing partial/default records.
const DEFAULT_PERSISTED_TURN_ID: &str = "turn_default";

/// Default message ID placeholder used when deserializing partial/default records.
const DEFAULT_PERSISTED_MESSAGE_ID: &str = "msg_default";

/// Default run ID placeholder used when deserializing partial/default records.
const DEFAULT_PERSISTED_RUN_ID: &str = "app_root";

/// Reference to a turn that was executing when the session last snapshot/crashed.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct InFlightTurnRef {
    /// Conversation containing the active turn.
    pub conv_id: ConversationId,
    /// Identifier of the turn currently generating or executing.
    pub turn_id: TurnId,
    /// Unix timestamp in seconds when the turn began execution.
    pub started_at_secs: u64,
}

impl Default for InFlightTurnRef {
    fn default() -> Self {
        Self {
            conv_id: ConversationId::new(DEFAULT_PERSISTED_CONV_ID),
            turn_id: TurnId::new(DEFAULT_PERSISTED_TURN_ID),
            started_at_secs: 0,
        }
    }
}

impl InFlightTurnRef {
    /// Creates a new [`InFlightTurnRef`].
    #[must_use]
    pub const fn new(conv_id: ConversationId, turn_id: TurnId, started_at_secs: u64) -> Self {
        Self {
            conv_id,
            turn_id,
            started_at_secs,
        }
    }
}

/// Strongly-typed identifier for a Radix KV cache snapshot (`L81.J`).
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize, Default)]
pub struct RadixKvSnapshotId(pub String);

impl RadixKvSnapshotId {
    /// Creates a new [`RadixKvSnapshotId`].
    #[must_use]
    pub fn new(id: impl Into<String>) -> Self {
        Self(id.into())
    }

    /// Returns a string slice of the snapshot identifier.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }

    /// Returns `true` if the snapshot ID string is empty.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
}

impl std::fmt::Display for RadixKvSnapshotId {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

/// Lifecycle status of a persisted async tool handle (`L81.J`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum PendingToolHandleStatus {
    /// Tool task is currently executing in the background.
    #[default]
    InFlight,
    /// Tool task completed and produced a serialized output payload.
    Completed {
        /// Serialized tool output text/JSON.
        output: String,
        /// Whether the tool succeeded.
        succeeded: bool,
    },
}

/// Durable handle to an in-flight or recently completed async tool invocation (`L81.J`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct PendingAsyncToolHandle {
    /// Durable async task identifier in `DurableOrchestrator`.
    pub task_id: flm_agent::AsyncTaskId,
    /// Tool call identifier (`call_...`) within the conversation turn.
    pub tool_call_id: String,
    /// Tool name (`shell`, `web_search`, etc.).
    pub tool_name: String,
    /// Serialized JSON arguments passed to the tool.
    pub arguments_json: String,
    /// Current execution status (`InFlight` or `Completed`).
    pub status: PendingToolHandleStatus,
}

impl Default for PendingAsyncToolHandle {
    fn default() -> Self {
        Self {
            task_id: flm_agent::AsyncTaskId::from_seq(0),
            tool_call_id: String::new(),
            tool_name: String::new(),
            arguments_json: String::new(),
            status: PendingToolHandleStatus::InFlight,
        }
    }
}

pub use flm_config::AdapterIdentity;

/// Per-conversation prefix cache lease bound to a specific [`AdapterIdentity`] (`L82.B`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct ConversationPrefixLease {
    /// Conversation owning this cached prefix.
    pub conversation_id: ConversationId,
    /// Adapter active when this prefix was cached (`None` = base model without `LoRA`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub adapter: Option<AdapterIdentity>,
    /// Deterministic prefix compatibility digest incorporating the conversation and adapter.
    pub prefix_digest: u64,
    /// Cached token count in this conversation's prefix.
    pub cached_tokens: usize,
    /// Generation counter incremented ONLY when this conversation's adapter or prefix is invalidated.
    pub generation: u64,
}

impl Default for ConversationPrefixLease {
    fn default() -> Self {
        Self {
            conversation_id: ConversationId::new(DEFAULT_PERSISTED_CONV_ID),
            adapter: None,
            prefix_digest: 0,
            cached_tokens: 0,
            generation: 0,
        }
    }
}

/// Computes a deterministic 64-bit FNV-1a prefix compatibility digest for `(conv_id, adapter, generation)` (`L82.B`).
#[must_use]
pub fn compute_conversation_prefix_digest(
    conv_id: &ConversationId,
    adapter: Option<&AdapterIdentity>,
    generation: u64,
) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in conv_id.as_str().as_bytes() {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(0x0100_0000_01b3);
    }
    hash ^= 0xfe;
    hash = hash.wrapping_mul(0x0100_0000_01b3);
    if let Some(adap) = adapter {
        hash ^= adap.prefix_fingerprint();
        hash = hash.wrapping_mul(0x0100_0000_01b3);
    }
    for b in generation.to_le_bytes() {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(0x0100_0000_01b3);
    }
    hash
}

/// Persistent workspace and interaction state for UI restoration across restarts.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(default)]
pub struct SessionState {
    /// Currently focused conversation ID, if any.
    pub active_conversation_id: Option<ConversationId>,
    /// DOM or scroll anchor to restore viewport position.
    pub scroll_anchor: Option<String>,
    /// Uncommitted draft text in the composer input box.
    pub composer_draft: String,
    /// Queued prompt backlog messages waiting to be sent.
    pub backlog: Vec<String>,
    /// Model identifier override active for this session.
    pub model_override: Option<String>,
    /// Session execution mode override (Standard, Autonomous, YOLO, Anonymous).
    pub session_mode_override: Option<SessionExecutionMode>,
    /// Serialized layout configuration for the workbench / split panes.
    pub workbench_layout: Option<String>,
    /// Primary/latest turn in flight when the session was persisted, if any.
    pub in_flight: Option<InFlightTurnRef>,
    /// All concurrently executing in-flight turns keyed by `turn_id` (`L80.F.1`).
    #[serde(default, skip_serializing_if = "std::collections::BTreeMap::is_empty")]
    pub in_flight_turns: std::collections::BTreeMap<TurnId, InFlightTurnRef>,
    /// Per-turn deterministic Radix KV cache snapshot identifiers (`L81.J`).
    #[serde(default, skip_serializing_if = "std::collections::BTreeMap::is_empty")]
    pub radix_kv_snapshots: std::collections::BTreeMap<TurnId, RadixKvSnapshotId>,
    /// Per-turn pending async tool handles for duplicate-free resume (`L81.J`).
    #[serde(default, skip_serializing_if = "std::collections::BTreeMap::is_empty")]
    pub pending_tool_handles: std::collections::BTreeMap<TurnId, Vec<PendingAsyncToolHandle>>,
    /// Active workspace context ({ root, cwd, vfs }) persisted across restarts (`L73.A.1`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub workspace_context: Option<flm_agent::WorkspaceContext>,
    /// Optional higher-tier advisor model configured for this session (`L78.B.1`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub advisor_model: Option<flm_config::ModelRef>,
    /// Default `LoRA` adapter seeded from `[session].default_adapter` for newly created conversations (`L82.B`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub default_adapter: Option<AdapterIdentity>,
    /// Per-conversation active `LoRA` adapter scope (`ConversationId -> Option<AdapterIdentity>`, `L82.B`).
    #[serde(default, skip_serializing_if = "std::collections::BTreeMap::is_empty")]
    pub conversation_adapters: std::collections::BTreeMap<ConversationId, Option<AdapterIdentity>>,
    /// Per-conversation cached Radix KV prefix leases (`ConversationId -> ConversationPrefixLease`, `L82.B`).
    #[serde(default, skip_serializing_if = "std::collections::BTreeMap::is_empty")]
    pub conversation_prefix_keys:
        std::collections::BTreeMap<ConversationId, ConversationPrefixLease>,
}

/// Session configuration alias carrying `advisor_model` and execution mode overrides (`L78.B.1`).
pub type SessionConfig = SessionState;

impl SessionState {
    /// Creates a default empty [`SessionState`].
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets the higher-tier advisor model for this session (`L78.B.1`).
    #[must_use]
    pub fn with_advisor_model(mut self, advisor_model: flm_config::ModelRef) -> Self {
        self.advisor_model = Some(advisor_model);
        self
    }

    /// Sets the active workspace context (`L73.A.1`).
    #[must_use]
    pub fn with_workspace_context(
        mut self,
        workspace_context: flm_agent::WorkspaceContext,
    ) -> Self {
        self.workspace_context = Some(workspace_context);
        self
    }

    /// Sets the active conversation ID.
    #[must_use]
    pub fn with_active_conversation(mut self, conv_id: ConversationId) -> Self {
        self.active_conversation_id = Some(conv_id);
        self
    }

    /// Sets the composer draft.
    #[must_use]
    pub fn with_composer_draft(mut self, draft: String) -> Self {
        self.composer_draft = draft;
        self
    }

    /// Sets the in-flight turn reference and records it in `in_flight_turns` (`L80.F.1`).
    #[must_use]
    pub fn with_in_flight(mut self, in_flight: InFlightTurnRef) -> Self {
        self.upsert_in_flight(in_flight);
        self
    }

    /// Inserts or updates an in-flight turn keyed by `turn_id` without clobbering concurrent turns (`L80.F.1`).
    pub fn upsert_in_flight(&mut self, in_flight: InFlightTurnRef) {
        self.in_flight_turns
            .insert(in_flight.turn_id.clone(), in_flight.clone());
        self.in_flight = Some(in_flight);
    }

    /// Removes a specific `turn_id` from the in-flight map and updates `in_flight` (`L80.F.1`).
    pub fn remove_in_flight(&mut self, turn_id: &TurnId) -> bool {
        let removed_map = self.in_flight_turns.remove(turn_id).is_some();
        let removed_primary = self
            .in_flight
            .as_ref()
            .is_some_and(|f| &f.turn_id == turn_id);
        if removed_primary {
            self.in_flight = self.in_flight_turns.values().next_back().cloned();
        }
        self.radix_kv_snapshots.remove(turn_id);
        self.pending_tool_handles.remove(turn_id);
        removed_map || removed_primary
    }

    /// Returns all active in-flight turns in deterministic `turn_id` order (`L80.F.1`).
    #[must_use]
    pub fn all_in_flight_turns(&self) -> Vec<InFlightTurnRef> {
        let mut list: Vec<InFlightTurnRef> = self.in_flight_turns.values().cloned().collect();
        if let Some(ref primary) = self.in_flight
            && !list.iter().any(|f| f.turn_id == primary.turn_id)
        {
            list.push(primary.clone());
        }
        list
    }

    /// Clears all in-flight turn references.
    pub fn clear_in_flight(&mut self) {
        self.in_flight = None;
        self.in_flight_turns.clear();
        self.radix_kv_snapshots.clear();
        self.pending_tool_handles.clear();
    }

    /// Seeds `conv_id` with `config_default` (or `self.default_adapter`) ONLY if `conv_id` does not
    /// yet have a persisted adapter record in `self.conversation_adapters` (`L82.B`).
    ///
    /// If `conv_id` was already persisted in the store, returns its recorded adapter unchanged
    /// so reloaded/resumed conversations never get overwritten by a later config default change.
    pub fn seed_conversation_adapter(
        &mut self,
        conv_id: &ConversationId,
        config_default: Option<&AdapterIdentity>,
    ) -> Option<AdapterIdentity> {
        if let Some(existing) = self.conversation_adapters.get(conv_id) {
            return existing.clone();
        }
        let seeded = config_default
            .cloned()
            .or_else(|| self.default_adapter.clone());
        self.conversation_adapters
            .insert(conv_id.clone(), seeded.clone());
        let digest = compute_conversation_prefix_digest(conv_id, seeded.as_ref(), 0);
        self.conversation_prefix_keys.insert(
            conv_id.clone(),
            ConversationPrefixLease {
                conversation_id: conv_id.clone(),
                adapter: seeded.clone(),
                prefix_digest: digest,
                cached_tokens: 0,
                generation: 0,
            },
        );
        seeded
    }

    /// Returns the active [`AdapterIdentity`] for `conv_id`, if any (`L82.B`).
    #[must_use]
    pub fn conversation_adapter(&self, conv_id: &ConversationId) -> Option<&AdapterIdentity> {
        self.conversation_adapters
            .get(conv_id)
            .and_then(Option::as_ref)
    }

    /// Switches `conv_id`'s active adapter to `new_adapter`, invalidating ONLY `conv_id`'s
    /// cached prefix lease while leaving all other concurrent conversations' prefix leases intact (`L82.B`).
    pub fn switch_conversation_adapter(
        &mut self,
        conv_id: &ConversationId,
        new_adapter: Option<AdapterIdentity>,
    ) -> ConversationPrefixLease {
        let changed = match self.conversation_adapters.get(conv_id) {
            Some(prev) => prev != &new_adapter,
            None => true,
        };
        self.conversation_adapters
            .insert(conv_id.clone(), new_adapter.clone());

        let prev_gen = self
            .conversation_prefix_keys
            .get(conv_id)
            .map_or(0, |lease| lease.generation);
        let prev_tokens = self
            .conversation_prefix_keys
            .get(conv_id)
            .map_or(0, |lease| lease.cached_tokens);
        let next_gen = if changed {
            prev_gen.saturating_add(1)
        } else {
            prev_gen
        };
        let next_tokens = if changed { 0 } else { prev_tokens };
        let digest = compute_conversation_prefix_digest(conv_id, new_adapter.as_ref(), next_gen);
        let lease = ConversationPrefixLease {
            conversation_id: conv_id.clone(),
            adapter: new_adapter,
            prefix_digest: digest,
            cached_tokens: next_tokens,
            generation: next_gen,
        };
        self.conversation_prefix_keys
            .insert(conv_id.clone(), lease.clone());
        lease
    }

    /// Records `cached_tokens` into `conv_id`'s [`ConversationPrefixLease`] under its active adapter (`L82.B`).
    pub fn record_conversation_prefix_tokens(
        &mut self,
        conv_id: &ConversationId,
        cached_tokens: usize,
    ) -> ConversationPrefixLease {
        let active_adapter = self.conversation_adapter(conv_id).cloned();
        let prev_gen = self
            .conversation_prefix_keys
            .get(conv_id)
            .map_or(0, |lease| lease.generation);
        let digest = compute_conversation_prefix_digest(conv_id, active_adapter.as_ref(), prev_gen);
        let lease = ConversationPrefixLease {
            conversation_id: conv_id.clone(),
            adapter: active_adapter,
            prefix_digest: digest,
            cached_tokens,
            generation: prev_gen,
        };
        self.conversation_prefix_keys
            .insert(conv_id.clone(), lease.clone());
        lease
    }

    /// Returns the [`ConversationPrefixLease`] for `conv_id`, if present (`L82.B`).
    #[must_use]
    pub fn conversation_prefix_lease(
        &self,
        conv_id: &ConversationId,
    ) -> Option<&ConversationPrefixLease> {
        self.conversation_prefix_keys.get(conv_id)
    }
}

/// Schema evolution contract (`L75.J.2`) for every persisted struct in `flm-chat`.
///
/// Ensures every persisted struct implements [`Default`], [`Serialize`], and
/// [`serde::de::DeserializeOwned`] and can be deserialized from `{}` (an empty or partial
/// v0 JSON object) without failing on newly added fields.
pub trait PersistedDefaultSchema: Default + Serialize + serde::de::DeserializeOwned {
    /// Deserializes `Self` from JSON bytes, backfilling any missing fields from [`Default::default`].
    ///
    /// # Errors
    /// Returns [`serde_json::Error`] if `bytes` is not valid JSON or has incompatible field types.
    fn from_json_with_defaults(bytes: &[u8]) -> Result<Self, serde_json::Error> {
        match serde_json::from_slice::<Self>(bytes) {
            Ok(direct) => return Ok(direct),
            Err(err) => {
                tracing::warn!(error = %err, "SessionState direct JSON parse failed; attempting field-by-field default merge");
            }
        }
        let default_value = serde_json::to_value(Self::default())?;
        let incoming_value: serde_json::Value = serde_json::from_slice(bytes)?;
        let merged = merge_json_defaults(default_value, incoming_value);
        serde_json::from_value(merged)
    }
}

/// Recursively merges `incoming` onto `default_val` so missing keys inherit their schema defaults.
#[must_use]
pub fn merge_json_defaults(
    default_val: serde_json::Value,
    incoming: serde_json::Value,
) -> serde_json::Value {
    match (default_val, incoming) {
        (serde_json::Value::Object(mut def_map), serde_json::Value::Object(inc_map)) => {
            for (k, inc_v) in inc_map {
                let merged_v = match def_map.remove(&k) {
                    Some(def_v) => merge_json_defaults(def_v, inc_v),
                    None => inc_v,
                };
                def_map.insert(k, merged_v);
            }
            serde_json::Value::Object(def_map)
        }
        (_, inc) => inc,
    }
}

impl Default for crate::types::ConversationSummary {
    fn default() -> Self {
        Self {
            id: ConversationId::new(DEFAULT_PERSISTED_CONV_ID),
            title: crate::tree::DEFAULT_CONVERSATION_TITLE.to_owned(),
            created_at: 0,
            updated_at: 0,
            message_count: 0,
            active_branch: crate::types::BranchId::new(crate::types::DEFAULT_BRANCH_ID),
            preset: crate::types::PresetId::default(),
            last_activity_at_ms: 0,
            is_pinned: false,
            is_archived: false,
            live_state: crate::overview::ConversationLiveState::Idle,
            unread_badge: crate::overview::UnreadBadgeKind::None,
            unread_turn_count: 0,
            last_read_at_ms: 0,
            last_message_preview: None,
            last_read_message_id: None,
            total_prompt_tokens: 0,
            total_completion_tokens: 0,
            tokens_per_second: 0,
            ttft_ms: 0,
        }
    }
}

impl Default for crate::tree::ConversationTree {
    fn default() -> Self {
        let mut tree = Self::new(
            ConversationId::new(DEFAULT_PERSISTED_CONV_ID),
            crate::types::PresetId::default(),
        );
        tree.created_at = 0;
        tree.updated_at = 0;
        tree
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl crate::app::ChatApp {
    fn configured_default_adapter(&self) -> Option<AdapterIdentity> {
        match self.config_service().snapshot() {
            Ok(snap) => snap.config.session.default_adapter.or_else(|| {
                self.inner
                    .config
                    .agent_config
                    .session
                    .default_adapter
                    .clone()
            }),
            Err(err) => {
                tracing::warn!(error = %err, "get_session_state failed; falling back to default session mode");
                self.inner
                    .config
                    .agent_config
                    .session
                    .default_adapter
                    .clone()
            }
        }
    }

    /// Returns the active [`AdapterIdentity`] for `conv_id` (`L82.B`).
    ///
    /// - If `conv_id` already has a persisted entry in `SessionState.conversation_adapters`,
    ///   returns that recorded adapter (even if `[session].default_adapter` later changed).
    /// - If `conv_id` has not been seeded yet, seeds it from `[session].default_adapter` and
    ///   persists the updated [`SessionState`] to the store.
    ///
    /// # Errors
    /// Returns [`crate::error::ChatError`] if loading or saving `SessionState` fails.
    pub async fn get_conversation_adapter(
        &self,
        conv_id: &ConversationId,
    ) -> Result<Option<AdapterIdentity>, crate::error::ChatError> {
        let mut session = self
            .get_session_state()
            .await?
            .unwrap_or_else(SessionState::default);
        if let Some(recorded) = session.conversation_adapters.get(conv_id) {
            return Ok(recorded.clone());
        }
        match self.get_conversation(conv_id).await {
            Ok(tree) => {
                if let Some(ref ad) = tree.active_adapter {
                    session
                        .conversation_adapters
                        .insert(conv_id.clone(), Some(ad.clone()));
                    self.put_session_state(&session).await?;
                    return Ok(Some(ad.clone()));
                }
            }
            Err(crate::error::ChatError::ConversationNotFound { .. }) => {}
            Err(err) => return Err(err),
        }
        let cfg_default = self.configured_default_adapter();
        let seeded = session.seed_conversation_adapter(conv_id, cfg_default.as_ref());
        self.put_session_state(&session).await?;
        Ok(seeded)
    }

    /// Switches `conv_id`'s active [`AdapterIdentity`], invalidating ONLY `conv_id`'s
    /// [`ConversationPrefixLease`] and persisting [`SessionState`] (`L82.B`).
    ///
    /// # Errors
    /// Returns [`crate::error::ChatError`] if loading or saving `SessionState` fails.
    pub async fn set_conversation_adapter(
        &self,
        conv_id: &ConversationId,
        adapter: Option<AdapterIdentity>,
    ) -> Result<ConversationPrefixLease, crate::error::ChatError> {
        let mut session = self
            .get_session_state()
            .await?
            .unwrap_or_else(SessionState::default);
        match self.get_conversation(conv_id).await {
            Ok(mut tree) => {
                tree.set_active_adapter(adapter.clone());
                self.save_tree(conv_id, tree, Vec::new()).await?;
            }
            Err(crate::error::ChatError::ConversationNotFound { .. }) => {}
            Err(err) => return Err(err),
        }
        let lease = session.switch_conversation_adapter(conv_id, adapter);
        self.put_session_state(&session).await?;
        let invalidated = self.invalidate_conversation_prefix(conv_id);
        tracing::debug!(%conv_id, invalidated, "Invalidated conversation prefix cache on adapter switch");
        Ok(lease)
    }

    /// Invalidates the cached KV prefix for a single conversation without affecting any other conversation (`L82.B`).
    #[must_use]
    pub fn invalidate_conversation_prefix(&self, conversation_id: &ConversationId) -> bool {
        let mut guard = match self.inner.execution_context.radix_kv_caches.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        guard.remove(conversation_id.as_str()).is_some()
    }

    /// Records `cached_tokens` into `conv_id`'s [`ConversationPrefixLease`] under its active adapter (`L82.B`).
    ///
    /// # Errors
    /// Returns [`crate::error::ChatError`] if loading or saving `SessionState` fails.
    pub async fn record_conversation_prefix_cache(
        &self,
        conv_id: &ConversationId,
        cached_tokens: usize,
    ) -> Result<ConversationPrefixLease, crate::error::ChatError> {
        let mut session = self
            .get_session_state()
            .await?
            .unwrap_or_else(SessionState::default);
        if !session.conversation_adapters.contains_key(conv_id) {
            let cfg_default = self.configured_default_adapter();
            let seeded_adapter = session.seed_conversation_adapter(conv_id, cfg_default.as_ref());
            tracing::debug!(
                %conv_id,
                ?seeded_adapter,
                "Seeded conversation adapter from configured default"
            );
        }
        let lease = session.record_conversation_prefix_tokens(conv_id, cached_tokens);
        self.put_session_state(&session).await?;
        Ok(lease)
    }

    /// Retrieves the persisted [`ConversationPrefixLease`] for `conv_id`, if any (`L82.B`).
    ///
    /// # Errors
    /// Returns [`crate::error::ChatError`] if loading `SessionState` fails.
    pub async fn get_conversation_prefix_lease(
        &self,
        conv_id: &ConversationId,
    ) -> Result<Option<ConversationPrefixLease>, crate::error::ChatError> {
        let session = self
            .get_session_state()
            .await?
            .unwrap_or_else(SessionState::default);
        Ok(session.conversation_prefix_lease(conv_id).cloned())
    }
}

impl Default for crate::studio_features::SubagentStateSnapshot {
    fn default() -> Self {
        Self {
            subagent_id: crate::run::RunId::new(DEFAULT_PERSISTED_RUN_ID),
            parent_run_id: None,
            conversation_id: ConversationId::new(DEFAULT_PERSISTED_CONV_ID),
            branch_id: crate::types::BranchId::new(crate::types::DEFAULT_BRANCH_ID),
            role: String::new(),
            model_id: String::new(),
            backend_id: String::new(),
            lifecycle_state: crate::studio_features::RunLifecycleState::default(),
            completed_steps: 0,
            key_findings: Vec::new(),
            modified_files: Vec::new(),
            updated_at_ms: 0,
        }
    }
}

impl Default for crate::studio_features::BookmarkEntry {
    fn default() -> Self {
        Self {
            id: String::new(),
            conversation_id: ConversationId::new(DEFAULT_PERSISTED_CONV_ID),
            branch_id: crate::types::BranchId::new(crate::types::DEFAULT_BRANCH_ID),
            message_id: crate::types::MessageId::new(DEFAULT_PERSISTED_MESSAGE_ID),
            label: String::new(),
            note: None,
            created_at_ms: 0,
        }
    }
}

impl PersistedDefaultSchema for SessionState {}
impl PersistedDefaultSchema for InFlightTurnRef {}
impl PersistedDefaultSchema for crate::types::ConversationSummary {}
impl PersistedDefaultSchema for crate::tree::ConversationTree {}
impl PersistedDefaultSchema for crate::studio_features::RunLifecycleState {}
impl PersistedDefaultSchema for crate::studio_features::SubagentStateSnapshot {}
impl PersistedDefaultSchema for crate::studio_features::BookmarkEntry {}

/// Compile-time witness asserting that a persisted type implements [`PersistedDefaultSchema`].
pub const fn assert_persisted_default_schema<T: PersistedDefaultSchema>() {}

/// Runs automatic schema migration (`v0 -> CURRENT_STORE_SCHEMA_VERSION`) inside the database
/// initialization write transaction (`L75.J.2`).
#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn migrate_store_schema_in_txn(
    txn: &redb::WriteTransaction,
    codec: &crate::redb_store::ValueCodec,
) -> Result<(), crate::error::ChatError> {
    use redb::ReadableTable as _;

    use crate::redb_store::{
        KEY_SESSION_STATE_CURRENT, META_INDEX_KEY, TABLE_BOOKMARKS, TABLE_META,
        TABLE_SESSION_STATE, TABLE_SNAPSHOTS, TABLE_SUBAGENT_STATES, store_error,
    };

    let stored_version = {
        let meta = txn
            .open_table(TABLE_META)
            .map_err(|err| store_error("open meta for schema check", err))?;
        match meta
            .get(META_SCHEMA_VERSION_KEY)
            .map_err(|err| store_error("get schema_version", err))?
        {
            Some(bytes) => match codec.decode::<u32>("meta", bytes.value()) {
                Ok(v) => v,
                Err(
                    crate::error::ChatError::DecryptionFailed { .. }
                    | crate::error::ChatError::Store { .. },
                ) => {
                    // Cannot decrypt meta table with current key/codec; defer decryption errors to query time.
                    return Ok(());
                }
                Err(err) => return Err(err),
            },
            None => LEGACY_V0_STORE_SCHEMA_VERSION,
        }
    };

    if stored_version > CURRENT_STORE_SCHEMA_VERSION {
        return Err(crate::error::ChatError::Store {
            details: format!(
                "unsupported store schema_version {stored_version} (max supported is {CURRENT_STORE_SCHEMA_VERSION})"
            ),
        });
    }

    if stored_version == CURRENT_STORE_SCHEMA_VERSION {
        return Ok(());
    }

    // Migrate v0 -> v1: normalize partial/legacy JSON records across tables using PersistedDefaultSchema
    {
        let mut session_table = txn
            .open_table(TABLE_SESSION_STATE)
            .map_err(|err| store_error("open session_state in v0->v1", err))?;
        let raw_opt = session_table
            .get(KEY_SESSION_STATE_CURRENT)
            .map_err(|err| store_error("get session_state in v0->v1", err))?
            .map(|g| g.value().to_vec());
        if let Some(raw_bytes) = raw_opt {
            let json = codec.decode_raw_json("session_state", &raw_bytes)?;
            let migrated = SessionState::from_json_with_defaults(&json)?;
            let encoded = codec.encode(&migrated)?;
            session_table
                .insert(KEY_SESSION_STATE_CURRENT, encoded.as_slice())
                .map_err(|err| store_error("insert migrated session_state", err))?;
        }
    }

    {
        let mut snapshots = txn
            .open_table(TABLE_SNAPSHOTS)
            .map_err(|err| store_error("open snapshots in v0->v1", err))?;
        let mut entries = Vec::new();
        for item in snapshots
            .iter()
            .map_err(|err| store_error("iter snapshots in v0->v1", err))?
        {
            let (k, v) = item.map_err(|err| store_error("read snapshot row in v0->v1", err))?;
            entries.push((k.value().to_owned(), v.value().to_vec()));
        }
        for (conv_id_str, raw_bytes) in entries {
            let json = codec.decode_raw_json("snapshots", &raw_bytes)?;
            let mut tree = crate::tree::ConversationTree::from_json_with_defaults(&json)?;
            if tree.conversation_id.as_str() == DEFAULT_PERSISTED_CONV_ID {
                tree.conversation_id = ConversationId::new(conv_id_str.clone());
            }
            let encoded = codec.encode(&tree)?;
            snapshots
                .insert(conv_id_str.as_str(), encoded.as_slice())
                .map_err(|err| store_error("insert migrated snapshot", err))?;
        }
    }

    {
        let mut subagents = txn
            .open_table(TABLE_SUBAGENT_STATES)
            .map_err(|err| store_error("open subagent_states in v0->v1", err))?;
        let mut entries = Vec::new();
        for item in subagents
            .iter()
            .map_err(|err| store_error("iter subagent_states in v0->v1", err))?
        {
            let (k, v) = item.map_err(|err| store_error("read subagent row in v0->v1", err))?;
            entries.push((k.value().to_owned(), v.value().to_vec()));
        }
        for (subagent_id_str, raw_bytes) in entries {
            let json = codec.decode_raw_json("subagent_states", &raw_bytes)?;
            let mut snap =
                crate::studio_features::SubagentStateSnapshot::from_json_with_defaults(&json)?;
            if snap.subagent_id.as_str() == DEFAULT_PERSISTED_RUN_ID {
                snap.subagent_id = crate::run::RunId::new(subagent_id_str.clone());
            }
            let encoded = codec.encode(&snap)?;
            subagents
                .insert(subagent_id_str.as_str(), encoded.as_slice())
                .map_err(|err| store_error("insert migrated subagent_state", err))?;
        }
    }

    {
        let mut bookmarks = txn
            .open_table(TABLE_BOOKMARKS)
            .map_err(|err| store_error("open bookmarks in v0->v1", err))?;
        let mut entries = Vec::new();
        for item in bookmarks
            .iter()
            .map_err(|err| store_error("iter bookmarks in v0->v1", err))?
        {
            let (k, v) = item.map_err(|err| store_error("read bookmark row in v0->v1", err))?;
            let (c_id, b_id) = k.value();
            entries.push(((c_id.to_owned(), b_id.to_owned()), v.value().to_vec()));
        }
        for ((conv_id_str, bm_id_str), raw_bytes) in entries {
            let json = codec.decode_raw_json("bookmarks", &raw_bytes)?;
            let mut bm = crate::studio_features::BookmarkEntry::from_json_with_defaults(&json)?;
            if bm.conversation_id.as_str() == DEFAULT_PERSISTED_CONV_ID {
                bm.conversation_id = ConversationId::new(conv_id_str.clone());
            }
            if bm.id.is_empty() {
                bm.id.clone_from(&bm_id_str);
            }
            let encoded = codec.encode(&bm)?;
            bookmarks
                .insert(
                    (conv_id_str.as_str(), bm_id_str.as_str()),
                    encoded.as_slice(),
                )
                .map_err(|err| store_error("insert migrated bookmark", err))?;
        }
    }

    {
        let mut meta = txn
            .open_table(TABLE_META)
            .map_err(|err| store_error("open meta in v0->v1", err))?;
        let raw_index_opt = meta
            .get(META_INDEX_KEY)
            .map_err(|err| store_error("get index in v0->v1", err))?
            .map(|g| g.value().to_vec());
        if let Some(raw_bytes) = raw_index_opt {
            let json = codec.decode_raw_json("meta", &raw_bytes)?;
            let items: Vec<serde_json::Value> = serde_json::from_slice(&json)?;
            let mut summaries = Vec::with_capacity(items.len());
            for item in items {
                let item_bytes = serde_json::to_vec(&item)?;
                summaries.push(crate::types::ConversationSummary::from_json_with_defaults(
                    &item_bytes,
                )?);
            }
            let encoded = codec.encode(&summaries)?;
            meta.insert(META_INDEX_KEY, encoded.as_slice())
                .map_err(|err| store_error("insert migrated index", err))?;
        }

        let version_bytes = codec.encode(&CURRENT_STORE_SCHEMA_VERSION)?;
        meta.insert(META_SCHEMA_VERSION_KEY, version_bytes.as_slice())
            .map_err(|err| store_error("insert schema_version", err))?;
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_session_state_default_and_roundtrip() {
        let state = SessionState::default();
        assert_eq!(state.active_conversation_id, None);
        assert_eq!(state.scroll_anchor, None);
        assert_eq!(state.composer_draft, "");
        assert_eq!(state.backlog.len(), 0);
        assert_eq!(state.model_override, None);
        assert_eq!(state.session_mode_override, None);
        assert_eq!(state.workbench_layout, None);
        assert_eq!(state.in_flight, None);

        let json = serde_json::to_string(&state).expect("serialize default");
        let restored: SessionState = serde_json::from_str(&json).expect("deserialize default");
        assert_eq!(state, restored);
    }

    #[test]
    fn test_session_state_with_in_flight() {
        let conv_id = ConversationId::new("conv_test");
        let turn_id = TurnId::new("turn_123");
        let in_flight = InFlightTurnRef::new(conv_id.clone(), turn_id, 1_700_000_000);

        let mut state = SessionState::new()
            .with_active_conversation(conv_id.clone())
            .with_composer_draft("Hello world draft".to_owned())
            .with_in_flight(in_flight.clone());
        state.session_mode_override = Some(SessionExecutionMode::Yolo);

        assert_eq!(state.active_conversation_id, Some(conv_id));
        assert_eq!(state.composer_draft, "Hello world draft");
        assert_eq!(state.in_flight, Some(in_flight));
        assert_eq!(
            state.session_mode_override,
            Some(SessionExecutionMode::Yolo)
        );

        let json = serde_json::to_string(&state).expect("serialize populated");
        let restored: SessionState = serde_json::from_str(&json).expect("deserialize populated");
        assert_eq!(state, restored);

        state.clear_in_flight();
        assert_eq!(state.in_flight, None);
    }
}
