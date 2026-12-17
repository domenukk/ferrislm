//! Strongly-typed persistence DTOs, sharded index/shard schemas, validated conversation IDs,
//! and control RPC wire types for [`super::OpfsChatStore`] (`L181.C`).

use std::{collections::BTreeMap, fmt};

use serde::{Deserialize, Serialize};

use crate::error::{Result, WebError};

/// Default OPFS index file path of the sharded web chat store.
pub const DEFAULT_WEB_CHAT_STORE_PATH: &str = "chat/index.json";

/// Default URI of the OPFS sharded web chat store index.
pub const DEFAULT_WEB_CHAT_STORE_LOCATION: &str = "opfs://chat/index.json";

/// Legacy monolithic OPFS chat store file path migrated transparently on first open.
pub const LEGACY_WEB_CHAT_STORE_PATH: &str = "chat/conversations_state.json";

/// Default OPFS directory containing per-conversation shard files (`chat/convs/<id>.json`).
pub const DEFAULT_WEB_CHAT_CONVS_DIR: &str = "chat/convs";

/// File extension appended to validated conversation IDs for per-conversation shard files.
pub const CHAT_STORE_SHARD_EXTENSION: &str = ".json";

/// Suffix appended to chat store paths for atomic `.tmp` write-and-rename staging.
pub const CHAT_STORE_TEMP_SUFFIX: &str = ".tmp";

/// Schema version for the wire / legacy monolithic [`WebChatStoreSnapshot`] document.
pub const WEB_CHAT_STORE_SCHEMA_VERSION: u32 = 1;

/// Schema version for the sharded [`WebChatStoreIndex`] and [`WebChatConversationShard`] documents.
pub const WEB_CHAT_STORE_SHARDED_SCHEMA_VERSION: u32 = 2;

/// Maximum byte length permitted for a [`ValidatedConversationId`] shard filename stem.
pub const MAX_CONVERSATION_ID_LEN: usize = 200;

const CONVERSATION_ID_SELF_DIR: &str = ".";
const CONVERSATION_ID_PARENT_DIR: &str = "..";
const CONVERSATION_ID_DOT_CHAR: char = '.';

const fn is_allowed_conversation_id_byte(byte: u8) -> bool {
    byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_' | b'.')
}

/// Strictly validated conversation identifier safe for single-leaf OPFS shard filenames
/// (`chat/convs/<id>.json`).
///
/// Rejects empty identifiers, overlong identifiers, path separators (`/` and `\`), NUL and
/// control bytes, relative traversal segments (`.` and `..`), leading/trailing dots, and
/// non-ASCII-filename characters so conversation IDs can never escape the shards directory.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ValidatedConversationId(String);

impl ValidatedConversationId {
    /// Validates `raw` as a safe single-segment conversation shard identifier.
    ///
    /// # Errors
    /// Returns [`WebError::Opfs`] if `raw` is empty, exceeds [`MAX_CONVERSATION_ID_LEN`],
    /// contains path separators, NUL/control bytes, relative traversal segments (`..`),
    /// leading/trailing dots, or disallowed filename characters.
    pub fn parse(raw: &str) -> Result<Self> {
        if raw.is_empty() {
            return Err(WebError::Opfs(
                "Invalid conversation ID: must not be empty".to_owned(),
            ));
        }
        if raw.len() > MAX_CONVERSATION_ID_LEN {
            return Err(WebError::Opfs(format!(
                "Invalid conversation ID: length {} exceeds maximum {MAX_CONVERSATION_ID_LEN}",
                raw.len()
            )));
        }
        if raw
            .bytes()
            .any(|byte| byte == b'\0' || byte == b'/' || byte == b'\\')
        {
            return Err(WebError::Opfs(format!(
                "Invalid conversation ID '{raw}': path separators and NUL bytes are forbidden"
            )));
        }
        if raw == CONVERSATION_ID_SELF_DIR
            || raw.contains(CONVERSATION_ID_PARENT_DIR)
            || raw.starts_with(CONVERSATION_ID_DOT_CHAR)
            || raw.ends_with(CONVERSATION_ID_DOT_CHAR)
        {
            return Err(WebError::Opfs(format!(
                "Invalid conversation ID '{raw}': relative path traversal and boundary dots are forbidden"
            )));
        }
        if !raw.bytes().all(is_allowed_conversation_id_byte) {
            return Err(WebError::Opfs(format!(
                "Invalid conversation ID '{raw}': only ASCII alphanumeric, '-', '_', and internal '.' characters are allowed"
            )));
        }
        Ok(Self(raw.to_owned()))
    }

    /// Returns the validated conversation identifier string slice.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }

    /// Returns the single-leaf OPFS shard filename (`<id>.json`).
    #[must_use]
    pub fn shard_filename(&self) -> String {
        format!("{}{CHAT_STORE_SHARD_EXTENSION}", self.0)
    }
}

impl AsRef<str> for ValidatedConversationId {
    fn as_ref(&self) -> &str {
        self.as_str()
    }
}

impl fmt::Display for ValidatedConversationId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

/// Execution lifecycle status of a persisted trajectory node in [`super::OpfsChatStore`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum WebPersistedNodeStatus {
    /// Turn or node completed normally.
    #[default]
    Completed,
    /// Turn is actively generating tokens or executing tools.
    InProgress,
    /// Turn is paused by the user or awaiting tool approval.
    Paused,
    /// Turn was interrupted by a browser reload or worker restart while in progress.
    Interrupted,
    /// Turn was explicitly cancelled/aborted by the user.
    Cancelled,
    /// Turn terminated with an error.
    Failed,
}

/// Persisted tool call record attached to an assistant trajectory node.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WebPersistedToolCall {
    /// Tool call identifier.
    pub id: String,
    /// Canonical tool name.
    pub name: String,
    /// Raw JSON arguments string.
    pub arguments_json: String,
}

/// Persisted tool result record attached to a tool/assistant trajectory node.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WebPersistedToolResult {
    /// Corresponding tool call identifier.
    pub call_id: String,
    /// Tool execution output text.
    pub output: String,
    /// Whether the tool execution resulted in an error.
    pub is_error: bool,
}

/// Persisted generation latency and throughput metrics for an assistant node (`L181.C`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WebPersistedTurnStats {
    /// Time to first generated token in milliseconds.
    pub ttft_ms: f64,
    /// Autoregressive decode throughput in tokens per second.
    pub decode_tok_s: f64,
    /// End-to-end turn duration in milliseconds.
    pub total_duration_ms: f64,
    /// Number of tool calls invoked during this turn.
    pub tool_call_count: u32,
    /// Number of generated tokens emitted.
    pub tokens_generated: u32,
    /// Number of prompt tokens evaluated.
    pub prompt_tokens: u32,
}

/// Persisted content-addressed multimodal attachment reference on a trajectory node (`L181.C`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WebPersistedAttachmentRef {
    /// Content-addressed SHA-256 digest in lowercase hex.
    pub hash: String,
    /// Display file name.
    pub name: String,
    /// MIME media type.
    pub mime_type: String,
    /// Original byte length.
    pub size_bytes: u64,
}

/// Persisted tool execution wall-clock timing record on an assistant node (`L181.C`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WebPersistedToolTiming {
    /// Tool call identifier.
    pub id: String,
    /// Execution duration in milliseconds.
    pub duration_ms: u64,
}

/// Persisted reference to an active in-flight turn in [`WebPersistedSessionState`] (`L181.C`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WebPersistedInFlightTurn {
    /// Conversation identifier running the turn.
    pub conv_id: String,
    /// Turn or message identifier.
    pub turn_id: String,
    /// Unix epoch start timestamp in seconds.
    pub started_at_secs: u64,
}

fn is_zero<T: Copy + Default + PartialEq>(val: &T) -> bool {
    *val == T::default()
}

/// Single node in a persisted conversation trajectory DAG.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct WebPersistedTrajectoryNode {
    /// Unique message/node identifier.
    pub id: String,
    /// Optional parent node identifier in the branch tree.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parent_id: Option<String>,
    /// Author role (`"system"`, `"user"`, `"assistant"`, `"tool"`).
    pub role: String,
    /// Main text content accumulated so far.
    pub content: String,
    /// Optional reasoning (`<think>`) trace accumulated so far.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_trace: Option<String>,
    /// Tool calls emitted in this node.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tool_calls: Vec<WebPersistedToolCall>,
    /// Tool results recorded in this node.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tool_results: Vec<WebPersistedToolResult>,
    /// Execution status of this node.
    #[serde(default)]
    pub status: WebPersistedNodeStatus,
    /// Creation timestamp in Unix epoch milliseconds.
    pub created_at_ms: u64,
    /// Optional model identifier that generated this assistant node.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model_id: Option<String>,
    /// Optional generated completion token count.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub completion_token_count: Option<u32>,
    /// Effective cumulative tokens attributed to this node.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub effective_tokens: u32,
    /// Optional per-turn latency/throughput telemetry.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stats: Option<WebPersistedTurnStats>,
    /// Multimodal attachment references associated with this node.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub attachments: Vec<WebPersistedAttachmentRef>,
    /// Sibling branch names rooted at this node.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub sibling_branches: Vec<String>,
    /// Active sibling branch index.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub active_sibling_index: u64,
    /// Tool call timing measurements for this node.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tool_timings: Vec<WebPersistedToolTiming>,
}

/// Persisted follow-up turn queued for a specific conversation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WebPersistedQueuedTurn {
    /// Unique queued item identifier.
    pub id: String,
    /// Target conversation identifier that owns this queued turn.
    pub conversation_id: String,
    /// Prompt text to submit when the conversation's active turn finishes.
    pub text: String,
    /// Attached image paths or URIs.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub image_paths: Vec<String>,
    /// Timestamp when the turn was queued (Unix epoch milliseconds).
    pub queued_at_ms: u64,
    /// Whether this item was promoted to an active steering note.
    #[serde(default)]
    pub is_steering: bool,
}

/// Complete persisted record for a single conversation in [`super::OpfsChatStore`].
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct WebPersistedConversation {
    /// Unique conversation identifier.
    pub id: String,
    /// User-visible conversation title.
    pub title: String,
    /// Creation timestamp in Unix epoch milliseconds.
    pub created_at_ms: u64,
    /// Last modification timestamp in Unix epoch milliseconds.
    pub updated_at_ms: u64,
    /// Active trajectory branch identifier (defaults to `"main"` when absent).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub active_branch: Option<String>,
    /// Conversation system-prompt preset identifier (defaults to `"assistant"` when absent).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub preset: Option<String>,
    /// Whether this conversation is pinned in the sidebar.
    #[serde(default)]
    pub is_pinned: bool,
    /// Whether this conversation is archived.
    #[serde(default)]
    pub is_archived: bool,
    /// Number of unread background messages/completions.
    #[serde(default)]
    pub unread_count: u32,
    /// Active branch leaf node identifier.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub active_leaf_id: Option<String>,
    /// Currently active turn identifier, if a turn is running or paused.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub active_turn_id: Option<String>,
    /// Whether the active turn or queue for this conversation is currently paused.
    #[serde(default)]
    pub is_turn_paused: bool,
    /// Ordered trajectory DAG nodes belonging to this conversation.
    #[serde(default)]
    pub nodes: Vec<WebPersistedTrajectoryNode>,
    /// Queued follow-up turns scoped strictly to this conversation.
    #[serde(default)]
    pub queued_turns: Vec<WebPersistedQueuedTurn>,
}

/// Compact summary row returned by [`WebControlRequest::ChatStoreList`] (`L181.C`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WebPersistedConversationSummary {
    /// Unique conversation identifier.
    pub id: String,
    /// User-visible conversation title.
    pub title: String,
    /// Creation timestamp in Unix epoch milliseconds.
    pub created_at_ms: u64,
    /// Last modification timestamp in Unix epoch milliseconds.
    pub updated_at_ms: u64,
    /// Number of persisted trajectory nodes.
    pub message_count: u64,
    /// Active branch name.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub active_branch: Option<String>,
    /// Preset identifier.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub preset: Option<String>,
    /// Whether pinned in sidebar.
    #[serde(default)]
    pub is_pinned: bool,
    /// Whether archived.
    #[serde(default)]
    pub is_archived: bool,
    /// Unread background item count.
    #[serde(default)]
    pub unread_count: u32,
}

impl WebPersistedConversation {
    /// Build a lightweight [`WebPersistedConversationSummary`] without cloning trajectory nodes.
    #[must_use]
    pub fn to_summary(&self) -> WebPersistedConversationSummary {
        WebPersistedConversationSummary {
            id: self.id.clone(),
            title: self.title.clone(),
            created_at_ms: self.created_at_ms,
            updated_at_ms: self.updated_at_ms,
            message_count: match u64::try_from(self.nodes.len()).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => u64::MAX,
            },
            active_branch: self.active_branch.clone(),
            preset: self.preset.clone(),
            is_pinned: self.is_pinned,
            is_archived: self.is_archived,
            unread_count: self.unread_count,
        }
    }
}

/// Persisted UI session state across browser reloads.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
pub struct WebPersistedSessionState {
    /// Most recently focused foreground conversation identifier.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub active_conversation_id: Option<String>,
    /// Currently selected model identifier (`model_override`).
    #[serde(
        default,
        alias = "model_override",
        skip_serializing_if = "Option::is_none"
    )]
    pub selected_model_id: Option<String>,
    /// Whether the right inspector drawer was open.
    #[serde(default)]
    pub is_right_inspector_open: bool,
    /// Optional scroll anchor message identifier.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scroll_anchor: Option<String>,
    /// Unsent composer draft preserved across page reloads.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub composer_draft: String,
    /// Queued prompt backlog preserved across page reloads.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub backlog: Vec<String>,
    /// Optional session execution mode override (`"standard"`, `"anonymous"`, `"yolo"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub session_mode_override: Option<String>,
    /// Optional serialized workbench layout token.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub workbench_layout: Option<String>,
    /// Optional active in-flight turn reference (cleared on reload recovery).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub in_flight: Option<WebPersistedInFlightTurn>,
}

/// Complete multi-conversation snapshot DTO used over Worker RPCs and in legacy v1
/// `opfs://chat/conversations_state.json` files.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WebChatStoreSnapshot {
    /// Schema version of the snapshot document.
    pub schema_version: u32,
    /// Persisted foreground session state.
    #[serde(default)]
    pub session: WebPersistedSessionState,
    /// Conversations keyed by conversation ID in deterministic order.
    #[serde(default)]
    pub conversations: BTreeMap<String, WebPersistedConversation>,
}

impl Default for WebChatStoreSnapshot {
    fn default() -> Self {
        Self {
            schema_version: WEB_CHAT_STORE_SCHEMA_VERSION,
            session: WebPersistedSessionState::default(),
            conversations: BTreeMap::new(),
        }
    }
}

/// Compact sharded index document persisted at `opfs://chat/index.json`.
///
/// Stores foreground [`WebPersistedSessionState`] and lightweight
/// [`WebPersistedConversationSummary`] rows so conversation listings avoid reading every
/// per-conversation shard under `chat/convs/`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WebChatStoreIndex {
    /// Schema version of the sharded index document ([`WEB_CHAT_STORE_SHARDED_SCHEMA_VERSION`]).
    pub schema_version: u32,
    /// Persisted foreground session state.
    #[serde(default)]
    pub session: WebPersistedSessionState,
    /// Conversation metadata rows keyed by validated conversation ID in deterministic order.
    #[serde(default)]
    pub entries: BTreeMap<String, WebPersistedConversationSummary>,
}

impl Default for WebChatStoreIndex {
    fn default() -> Self {
        Self {
            schema_version: WEB_CHAT_STORE_SHARDED_SCHEMA_VERSION,
            session: WebPersistedSessionState::default(),
            entries: BTreeMap::new(),
        }
    }
}

impl WebChatStoreIndex {
    /// Builds and validates a [`WebChatStoreIndex`] from an in-memory [`WebChatStoreSnapshot`].
    ///
    /// # Errors
    /// Returns [`WebError::Opfs`] if any conversation ID fails validation or disagrees with its
    /// map key.
    pub fn from_snapshot(snapshot: &WebChatStoreSnapshot) -> Result<Self> {
        let mut entries = BTreeMap::new();
        for (key, conv) in &snapshot.conversations {
            let validated = ValidatedConversationId::parse(key)?;
            if validated.as_str() != conv.id {
                return Err(WebError::Opfs(format!(
                    "Conversation key '{key}' does not match conversation.id '{}'",
                    conv.id
                )));
            }
            entries.insert(key.clone(), conv.to_summary());
        }
        Ok(Self {
            schema_version: WEB_CHAT_STORE_SHARDED_SCHEMA_VERSION,
            session: snapshot.session.clone(),
            entries,
        })
    }

    /// Returns all indexed conversation summaries sorted by descending `updated_at_ms`, then
    /// ascending `id`.
    #[must_use]
    pub fn ordered_summaries(&self) -> Vec<WebPersistedConversationSummary> {
        let mut summaries: Vec<WebPersistedConversationSummary> =
            self.entries.values().cloned().collect();
        summaries.sort_by(|a, b| {
            b.updated_at_ms
                .cmp(&a.updated_at_ms)
                .then_with(|| a.id.cmp(&b.id))
        });
        summaries
    }

    /// Validates schema version and all indexed conversation IDs/keys against path traversal.
    ///
    /// # Errors
    /// Returns [`WebError::Opfs`] if the schema version is unsupported, an ID is invalid, or an
    /// entry key disagrees with `entry.id`.
    pub fn validate(&self, path: &str) -> Result<()> {
        if self.schema_version != WEB_CHAT_STORE_SHARDED_SCHEMA_VERSION {
            return Err(WebError::Opfs(format!(
                "Unsupported OPFS chat index schema version {} in '{path}' (expected {WEB_CHAT_STORE_SHARDED_SCHEMA_VERSION})",
                self.schema_version
            )));
        }
        for (key, summary) in &self.entries {
            let validated = ValidatedConversationId::parse(key)?;
            if validated.as_str() != summary.id {
                return Err(WebError::Opfs(format!(
                    "OPFS chat index '{path}' key '{key}' does not match entry id '{}'",
                    summary.id
                )));
            }
        }
        Ok(())
    }
}

/// On-disk single-conversation shard persisted at `opfs://chat/convs/<id>.json`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WebChatConversationShard {
    /// Schema version of the shard document ([`WEB_CHAT_STORE_SHARDED_SCHEMA_VERSION`]).
    pub schema_version: u32,
    /// Complete persisted conversation record and trajectory DAG.
    pub conversation: WebPersistedConversation,
}

impl WebChatConversationShard {
    /// Wraps `conversation` in a schema-versioned [`WebChatConversationShard`].
    #[must_use]
    pub const fn new(conversation: WebPersistedConversation) -> Self {
        Self {
            schema_version: WEB_CHAT_STORE_SHARDED_SCHEMA_VERSION,
            conversation,
        }
    }

    /// Validates that this shard has the expected schema version and matches `expected_id`.
    ///
    /// # Errors
    /// Returns [`WebError::Opfs`] if the schema version is unsupported or `conversation.id`
    /// differs from `expected_id`.
    pub fn validate_for(&self, expected_id: &ValidatedConversationId, path: &str) -> Result<()> {
        if self.schema_version != WEB_CHAT_STORE_SHARDED_SCHEMA_VERSION {
            return Err(WebError::Opfs(format!(
                "Unsupported OPFS chat shard schema version {} in '{path}' (expected {WEB_CHAT_STORE_SHARDED_SCHEMA_VERSION})",
                self.schema_version
            )));
        }
        if self.conversation.id != expected_id.as_str() {
            return Err(WebError::Opfs(format!(
                "OPFS chat shard '{path}' conversation.id '{}' does not match expected '{expected_id}'",
                self.conversation.id
            )));
        }
        Ok(())
    }
}

/// RPC envelope for reading and mutating [`super::OpfsChatStore`], per-turn pause/resume controls,
/// and live Hugging Face Hub discovery over the Web Worker JSON channel (`wasm_worker_entry.rs`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "control_op", rename_all = "snake_case")]
pub enum WebControlRequest {
    /// Pause an active generation stream by request ID and/or turn ID.
    PauseTurn {
        /// Associated request identifier if known.
        #[serde(default)]
        request_id: Option<u64>,
        /// Associated turn or conversation identifier if known.
        #[serde(default)]
        turn_id: Option<String>,
    },
    /// Resume a paused generation stream by request ID and/or turn ID.
    ResumeTurn {
        /// Associated request identifier if known.
        #[serde(default)]
        request_id: Option<u64>,
        /// Associated turn or conversation identifier if known.
        #[serde(default)]
        turn_id: Option<String>,
    },
    /// Query whether a turn or request is currently paused.
    QueryTurnPaused {
        /// Request identifier for the response envelope.
        request_id: u64,
        /// Target generation request ID.
        #[serde(default)]
        target_request_id: Option<u64>,
        /// Target turn or conversation ID.
        #[serde(default)]
        turn_id: Option<String>,
    },
    /// Load the full [`WebChatStoreSnapshot`] from OPFS (recovering any interrupted in-flight turns).
    #[serde(alias = "chat_store_load")]
    LoadChatStoreSnapshot {
        /// Request identifier for the response envelope.
        request_id: u64,
        /// Whether to transition any lingering `InProgress` nodes from a prior crash/reload to `Interrupted`.
        #[serde(default)]
        recover_in_flight: bool,
    },
    /// Persist an updated [`WebChatStoreSnapshot`] atomically to OPFS.
    #[serde(alias = "chat_store_save")]
    SaveChatStoreSnapshot {
        /// Request identifier for the response envelope.
        request_id: u64,
        /// Complete snapshot to persist.
        snapshot: WebChatStoreSnapshot,
    },
    /// Upsert a single [`WebPersistedConversation`] and optional session state in OPFS.
    #[serde(alias = "chat_store_upsert")]
    UpsertConversation {
        /// Request identifier for the response envelope.
        request_id: u64,
        /// Conversation record to insert or update.
        conversation: WebPersistedConversation,
        /// Optional updated session state.
        #[serde(default)]
        session: Option<WebPersistedSessionState>,
    },
    /// Delete a conversation from OPFS by ID.
    #[serde(alias = "chat_store_delete")]
    DeleteConversation {
        /// Request identifier for the response envelope.
        request_id: u64,
        /// Conversation ID to remove.
        conversation_id: String,
    },
    /// List conversation summaries sorted by descending `updated_at_ms` from OPFS (`L181.C`).
    ChatStoreList {
        /// Request identifier for the response envelope.
        request_id: u64,
    },
    /// Fetch a single persisted conversation and its full trajectory from OPFS (`L181.C`).
    ChatStoreGet {
        /// Request identifier for the response envelope.
        request_id: u64,
        /// Target conversation identifier.
        conversation_id: String,
    },
    /// Persist only the foreground [`WebPersistedSessionState`] atomically in OPFS (`L181.C`).
    ChatStorePutSession {
        /// Request identifier for the response envelope.
        request_id: u64,
        /// Updated session state.
        session: WebPersistedSessionState,
    },
    /// Enqueue a follow-up turn for a conversation in OPFS (`L181.C`).
    ChatStoreEnqueueTurn {
        /// Request identifier for the response envelope.
        request_id: u64,
        /// Queued turn descriptor.
        item: WebPersistedQueuedTurn,
    },
    /// Pop the next non-steering queued turn for a conversation from OPFS (`L181.C`).
    ChatStoreDequeueTurn {
        /// Request identifier for the response envelope.
        request_id: u64,
        /// Target conversation identifier.
        conversation_id: String,
    },
    /// Query Hugging Face Hub `/api/models` live via [`flm_get::HubClient`] with metadata enrichment.
    SearchHubModels {
        /// Request identifier for the response envelope.
        request_id: u64,
        /// Strongly-typed discovery filter, sort, and endpoint parameters.
        #[serde(flatten)]
        params: crate::worker::worker_hub_search::WebHubSearchParams,
    },
    /// Query live engine residency, OPFS multiplexer, and Tier-2 `PreadBundleCache` telemetry (`L185.C`).
    EngineDiagnostics {
        /// Request identifier for the response envelope.
        request_id: u64,
    },
}

/// Strongly-typed Web Worker engine, OPFS multiplexer, and Tier-2 `PreadBundleCache` diagnostics (`L185.C`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WebEngineDiagnostics {
    /// Active model identifier loaded on the worker, if any.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model_name: Option<String>,
    /// Whether an active [`flm_engine::Engine`] and [`flm_tokenizer::Tokenizer`] are loaded.
    pub engine_loaded: bool,
    /// Whether 100% of routed experts fit in the GPU [`flm_stream::SlotPool`].
    pub is_fully_resident: bool,
    /// Number of cached warm sessions currently retained by [`crate::WebLocalBackend`].
    pub cached_sessions_count: usize,
    /// GPU [`flm_stream::SlotPool`] resident expert count (`0` when non-streaming or unloaded).
    pub gpu_slot_resident_experts: usize,
    /// GPU [`flm_stream::SlotPool`] total assignable slot capacity (`0` when non-streaming or unloaded).
    pub gpu_slot_capacity: usize,
    /// Tier-2 Wasm RAM [`flm_stream::PreadBundleCacheStats`] snapshot when backed by a non-mapped store (`L185.C`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pread_bundle_cache: Option<flm_stream::PreadBundleCacheStats>,
    /// Worker [`crate::OpfsMultiplexerStats`] handle-budget and priority telemetry.
    pub opfs_multiplexer: crate::OpfsMultiplexerStats,
    /// Current Wasm linear-memory footprint in bytes (`0` on native host targets).
    pub wasm_linear_memory_bytes: u64,
}

impl WebControlRequest {
    /// Returns the response `request_id` associated with this control request, if present.
    #[must_use]
    pub const fn request_id(&self) -> Option<u64> {
        match self {
            Self::PauseTurn { request_id, .. } | Self::ResumeTurn { request_id, .. } => *request_id,
            Self::QueryTurnPaused { request_id, .. }
            | Self::LoadChatStoreSnapshot { request_id, .. }
            | Self::SaveChatStoreSnapshot { request_id, .. }
            | Self::UpsertConversation { request_id, .. }
            | Self::DeleteConversation { request_id, .. }
            | Self::ChatStoreList { request_id }
            | Self::ChatStoreGet { request_id, .. }
            | Self::ChatStorePutSession { request_id, .. }
            | Self::ChatStoreEnqueueTurn { request_id, .. }
            | Self::ChatStoreDequeueTurn { request_id, .. }
            | Self::SearchHubModels { request_id, .. }
            | Self::EngineDiagnostics { request_id } => Some(*request_id),
        }
    }

    /// Returns `true` when this control request targets [`super::OpfsChatStore`] (`L181.C`).
    #[must_use]
    pub const fn is_chat_store_op(&self) -> bool {
        matches!(
            self,
            Self::LoadChatStoreSnapshot { .. }
                | Self::SaveChatStoreSnapshot { .. }
                | Self::UpsertConversation { .. }
                | Self::DeleteConversation { .. }
                | Self::ChatStoreList { .. }
                | Self::ChatStoreGet { .. }
                | Self::ChatStorePutSession { .. }
                | Self::ChatStoreEnqueueTurn { .. }
                | Self::ChatStoreDequeueTurn { .. }
        )
    }
}

/// Wire event discriminator emitted when background scheduled scripts/subagents enqueue turns into OPFS conversations.
pub const WORKER_EVENT_TRAJECTORY_WAKEUP_ENQUEUED: &str = "trajectory_wakeup_enqueued";

/// Typed response returned by [`super::pump_shared_web_terminal_wakeups`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WebTrajectoryWakeupPumpResponse {
    /// Canonical event discriminator (`"trajectory_wakeup_enqueued"`).
    #[serde(rename = "type")]
    pub msg_type: String,
    /// Whether the shared browser terminal session inbox has queued wakeups.
    pub has_session_wakeups: bool,
    /// Newly persisted per-conversation wakeup turns enqueued into [`super::OpfsChatStore`].
    #[serde(default)]
    pub enqueued_turns: Vec<WebPersistedQueuedTurn>,
}

/// Response envelope emitted for [`WebControlRequest`] operations.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum WebControlResponse {
    /// Acknowledgement of a turn pause/resume state change or query.
    TurnPauseState {
        /// Associated request identifier.
        request_id: u64,
        /// Target turn identifier, if any.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        turn_id: Option<String>,
        /// Whether the target turn/request is currently paused.
        paused: bool,
    },
    /// Snapshot loaded from [`super::OpfsChatStore`].
    ChatStoreSnapshotReady {
        /// Associated request identifier.
        request_id: u64,
        /// Current persisted snapshot.
        snapshot: WebChatStoreSnapshot,
    },
    /// Compact acknowledgement for mutating [`super::OpfsChatStore`] write operations.
    ChatStoreAck {
        /// Associated request identifier.
        request_id: u64,
    },
    /// Ordered conversation summaries answering [`WebControlRequest::ChatStoreList`] (`L181.C`).
    ChatStoreConversationsList {
        /// Associated request identifier.
        request_id: u64,
        /// Persisted conversation summaries ordered by descending `updated_at_ms`.
        conversations: Vec<WebPersistedConversationSummary>,
        /// Current persisted session state.
        session: WebPersistedSessionState,
    },
    /// Single conversation trajectory answering [`WebControlRequest::ChatStoreGet`] (`L181.C`).
    ChatStoreConversationReady {
        /// Associated request identifier.
        request_id: u64,
        /// Matching conversation if present in OPFS.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        conversation: Option<WebPersistedConversation>,
    },
    /// Dequeued turn answering [`WebControlRequest::ChatStoreDequeueTurn`] (`L181.C`).
    ChatStoreQueuedTurnReady {
        /// Associated request identifier.
        request_id: u64,
        /// Target conversation identifier.
        conversation_id: String,
        /// Popped queued turn, or `None` when empty/paused.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        queued_turn: Option<WebPersistedQueuedTurn>,
    },
    /// Enriched Hugging Face Hub model summaries answering [`WebControlRequest::SearchHubModels`].
    HubModelsList {
        /// Associated request identifier.
        request_id: u64,
        /// Discovered and enriched model cards.
        models: Vec<crate::worker::worker_hub_search::WebHubModelCard>,
    },
    /// Live engine residency, OPFS multiplexer, and Tier-2 `PreadBundleCache` diagnostics answering [`WebControlRequest::EngineDiagnostics`] (`L185.C`).
    EngineDiagnosticsReady {
        /// Associated request identifier.
        request_id: u64,
        /// Typed engine and Tier-2 cache telemetry snapshot.
        diagnostics: WebEngineDiagnostics,
    },
}
