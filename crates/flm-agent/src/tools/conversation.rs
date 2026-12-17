//! Conversation search tool for searching past chat turns and message history.

use std::sync::{Arc, RwLock};

use serde::{Deserialize, Serialize};

use crate::{
    permission::Permission,
    tool::{Tool, ToolError, ToolSpec},
};

/// Default trajectory identifier for the primary foreground agent session.
pub const DEFAULT_SELF_TRAJECTORY_STR: &str = "self";

/// Minimum allowed search result limit (`1`).
pub const MIN_CONVERSATION_SEARCH_LIMIT: usize = 1;

/// Maximum allowed search result limit (`100`).
pub const MAX_CONVERSATION_SEARCH_LIMIT: usize = 100;

/// Strongly-typed trajectory identifier (`"self"`, `"sub_0001"`, `"conv_42"`).
#[derive(
    Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize, schemars::JsonSchema,
)]
#[serde(transparent)]
pub struct TrajectoryId(String);

impl Default for TrajectoryId {
    fn default() -> Self {
        Self::self_trajectory()
    }
}

impl TrajectoryId {
    /// Creates a new [`TrajectoryId`], defaulting empty/whitespace strings to `"self"`.
    #[must_use]
    pub fn new(id: impl Into<String>) -> Self {
        let s = id.into();
        let trimmed = s.trim();
        if trimmed.is_empty() {
            Self(DEFAULT_SELF_TRAJECTORY_STR.to_owned())
        } else {
            Self(trimmed.to_owned())
        }
    }

    /// Returns the canonical `"self"` [`TrajectoryId`].
    #[must_use]
    pub fn self_trajectory() -> Self {
        Self(DEFAULT_SELF_TRAJECTORY_STR.to_owned())
    }

    /// Returns the underlying string slice.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }

    /// Returns `true` if this trajectory identifier refers to the calling agent's own trajectory (`"self"`).
    #[must_use]
    pub fn is_self(&self) -> bool {
        self.0 == DEFAULT_SELF_TRAJECTORY_STR
    }
}

impl std::fmt::Display for TrajectoryId {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl AsRef<str> for TrajectoryId {
    fn as_ref(&self) -> &str {
        &self.0
    }
}

impl std::borrow::Borrow<str> for TrajectoryId {
    fn borrow(&self) -> &str {
        &self.0
    }
}

impl From<&str> for TrajectoryId {
    fn from(s: &str) -> Self {
        Self::new(s)
    }
}

impl From<String> for TrajectoryId {
    fn from(s: String) -> Self {
        Self::new(s)
    }
}

impl From<&String> for TrajectoryId {
    fn from(s: &String) -> Self {
        Self::new(s.as_str())
    }
}

/// Strongly-typed speaker role for recorded trajectory turns (`user`, `assistant`, `tool`, `system`, `subagent_report`).
#[derive(
    Debug,
    Clone,
    Copy,
    PartialEq,
    Eq,
    PartialOrd,
    Ord,
    Hash,
    Serialize,
    Deserialize,
    schemars::JsonSchema,
)]
#[serde(rename_all = "snake_case")]
pub enum TurnSpeakerRole {
    /// System prompt or runtime directive turn.
    System,
    /// User prompt or follow-up message turn.
    User,
    /// Assistant reasoning / response turn.
    Assistant,
    /// Tool execution output / observation turn.
    Tool,
    /// Structured handoff report from a child subagent (`report_to_parent`).
    #[serde(alias = "subagent")]
    SubagentReport,
}

impl TurnSpeakerRole {
    /// Returns the canonical lowercase wire string for this speaker role.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::System => "system",
            Self::User => "user",
            Self::Assistant => "assistant",
            Self::Tool => "tool",
            Self::SubagentReport => "subagent_report",
        }
    }
}

impl std::fmt::Display for TurnSpeakerRole {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

impl From<crate::Role> for TurnSpeakerRole {
    fn from(role: crate::Role) -> Self {
        match role {
            crate::Role::System => Self::System,
            crate::Role::User => Self::User,
            crate::Role::Assistant => Self::Assistant,
            crate::Role::Tool => Self::Tool,
        }
    }
}

impl From<&str> for TurnSpeakerRole {
    fn from(s: &str) -> Self {
        match s.trim().to_ascii_lowercase().as_str() {
            "system" => Self::System,
            "assistant" | "model" => Self::Assistant,
            "tool" | "observation" => Self::Tool,
            "subagent_report" | "subagent" => Self::SubagentReport,
            _ => Self::User,
        }
    }
}

impl From<String> for TurnSpeakerRole {
    fn from(s: String) -> Self {
        Self::from(s.as_str())
    }
}

impl From<&String> for TurnSpeakerRole {
    fn from(s: &String) -> Self {
        Self::from(s.as_str())
    }
}

impl From<TurnSpeakerRole> for String {
    fn from(role: TurnSpeakerRole) -> Self {
        role.as_str().to_owned()
    }
}

impl PartialEq<&str> for TurnSpeakerRole {
    fn eq(&self, other: &&str) -> bool {
        self.as_str().eq_ignore_ascii_case(other.trim())
    }
}

/// Strongly-typed, bounded search result limit (`1..=100`, default `10`).
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, schemars::JsonSchema,
)]
#[serde(transparent)]
pub struct SearchResultLimit(usize);

impl SearchResultLimit {
    /// Constructs a [`SearchResultLimit`] clamped to `MIN_CONVERSATION_SEARCH_LIMIT..=MAX_CONVERSATION_SEARCH_LIMIT` (`1..=100`).
    #[must_use]
    pub const fn new(raw: usize) -> Self {
        let clamped = if raw < MIN_CONVERSATION_SEARCH_LIMIT {
            MIN_CONVERSATION_SEARCH_LIMIT
        } else if raw > MAX_CONVERSATION_SEARCH_LIMIT {
            MAX_CONVERSATION_SEARCH_LIMIT
        } else {
            raw
        };
        Self(clamped)
    }

    /// Returns the bounded `usize` value (`1..=100`).
    #[must_use]
    pub const fn get(self) -> usize {
        self.0
    }
}

impl Default for SearchResultLimit {
    fn default() -> Self {
        Self(DEFAULT_CONVERSATION_SEARCH_LIMIT)
    }
}

impl From<usize> for SearchResultLimit {
    fn from(raw: usize) -> Self {
        Self::new(raw)
    }
}

impl<'de> Deserialize<'de> for SearchResultLimit {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        let raw = usize::deserialize(deserializer)?;
        Ok(Self::new(raw))
    }
}

/// Redacts `FLM_MASTER_KEY=<value>` assignments so trajectory archives never leak master keys.
#[must_use]
pub fn redact_master_key_in_turn_content(input: &str) -> String {
    const KEY_NAME: &str = "FLM_MASTER_KEY";
    if !input.to_ascii_uppercase().contains(KEY_NAME) {
        return input.to_owned();
    }
    let mut out = String::with_capacity(input.len());
    let upper = input.to_ascii_uppercase();
    let mut cursor = 0usize;
    while let Some(rel_idx) = upper[cursor..].find(KEY_NAME) {
        let abs_idx = cursor + rel_idx;
        out.push_str(&input[cursor..abs_idx]);
        let after_key = abs_idx + KEY_NAME.len();
        let rest = &input[after_key..];
        let trimmed_rest = rest.trim_start_matches([' ', '\t']);
        if let Some(after_eq) = trimmed_rest
            .strip_prefix('=')
            .or_else(|| trimmed_rest.strip_prefix(':'))
        {
            let val_trimmed = after_eq.trim_start_matches([' ', '\t', '"', '\'']);
            let val_len = val_trimmed
                .find(|c: char| c.is_whitespace() || matches!(c, '"' | '\'' | ',' | ';' | ')'))
                .unwrap_or(val_trimmed.len());
            let consumed_in_rest = rest.len() - val_trimmed.len() + val_len;
            out.push_str("FLM_MASTER_KEY=[REDACTED]");
            cursor = after_key + consumed_in_rest;
        } else {
            out.push_str(&input[abs_idx..after_key]);
            cursor = after_key;
        }
    }
    out.push_str(&input[cursor..]);
    out
}

/// Record of a conversation turn for indexing and searching (including pre-compaction turns).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct ConversationTurnRecord {
    /// Strongly-typed trajectory identifier (`"self"`, `"sub_0001"`, etc.).
    #[serde(default)]
    pub trajectory_id: TrajectoryId,
    /// Turn index within the trajectory.
    pub turn_index: usize,
    /// Strongly-typed speaker role (`user`, `assistant`, `system`, `tool`, `subagent_report`).
    pub role: TurnSpeakerRole,
    /// Redacted text content of the turn.
    pub content: String,
    /// True if this turn was evicted/summarized out of the active prompt context window by compaction
    /// (`ConversationCompactor`), allowing the agent to recover exact pre-compaction details on demand.
    #[serde(default)]
    pub compacted: bool,
    /// True if this turn ingested untrusted external/web data (`TurnTaint`).
    #[serde(default)]
    pub tainted: bool,
    /// Creation timestamp in Unix milliseconds.
    #[serde(default)]
    pub timestamp_ms: u64,
}

/// Maximum bytes retained per turn in [`ConversationHistoryIndex`] so bulky tool outputs
/// or reasoning traces never bloat RAM during long trajectories.
pub const MAX_INDEXED_TURN_BYTES: usize = 4 * 1024;

/// Maximum number of turns retained in memory by [`ConversationHistoryIndex`] (ring buffer).
pub const MAX_INDEXED_HISTORY_TURNS: usize = 256;

#[derive(Debug, Default)]
struct HistoryIndexState {
    trajectory_id: TrajectoryId,
    turns: std::collections::VecDeque<ConversationTurnRecord>,
    next_turn_index: usize,
}

/// Bounded in-memory search index of recent and compacted conversation turns.
#[derive(Debug, Clone, Default)]
pub struct ConversationHistoryIndex {
    state: Arc<RwLock<HistoryIndexState>>,
}

impl ConversationHistoryIndex {
    /// Creates a new empty `ConversationHistoryIndex`.
    #[must_use]
    pub fn new() -> Self {
        Self {
            state: Arc::new(RwLock::new(HistoryIndexState {
                trajectory_id: TrajectoryId::self_trajectory(),
                turns: std::collections::VecDeque::new(),
                next_turn_index: 0,
            })),
        }
    }

    /// Creates a new `ConversationHistoryIndex` labeled with `trajectory_id`.
    #[must_use]
    pub fn with_trajectory_id(trajectory_id: impl Into<TrajectoryId>) -> Self {
        Self {
            state: Arc::new(RwLock::new(HistoryIndexState {
                trajectory_id: trajectory_id.into(),
                turns: std::collections::VecDeque::new(),
                next_turn_index: 0,
            })),
        }
    }

    /// Sets the trajectory identifier on this index and backfills existing records.
    pub fn set_trajectory_id(&self, trajectory_id: impl Into<TrajectoryId>) {
        let tid = trajectory_id.into();
        let mut guard = match self.state.write() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        guard.trajectory_id = tid.clone();
        for t in &mut guard.turns {
            t.trajectory_id = tid.clone();
        }
    }

    fn current_epoch_millis() -> u64 {
        flm_common::Clock::now_epoch_ms()
    }

    /// Adds a turn to the bounded index, truncating oversized payloads to [`MAX_INDEXED_TURN_BYTES`]
    /// and evicting the oldest turn when exceeding [`MAX_INDEXED_HISTORY_TURNS`].
    pub fn add_turn(&self, role: impl Into<TurnSpeakerRole>, content: impl Into<String>) {
        self.add_turn_with_timestamp(role, content, Self::current_epoch_millis());
    }

    /// Adds a turn with explicit `compacted` and `tainted` metadata.
    pub fn add_turn_full(
        &self,
        role: impl Into<TurnSpeakerRole>,
        content: impl Into<String>,
        compacted: bool,
        tainted: bool,
    ) {
        let content_str = content.into();
        self.insert_record(
            role.into(),
            &content_str,
            compacted,
            tainted,
            Self::current_epoch_millis(),
        );
    }

    /// Adds a turn with an explicit millisecond timestamp to the bounded index.
    pub fn add_turn_with_timestamp(
        &self,
        role: impl Into<TurnSpeakerRole>,
        content: impl Into<String>,
        timestamp_ms: u64,
    ) {
        let content_str = content.into();
        self.insert_record(role.into(), &content_str, false, false, timestamp_ms);
    }

    /// Replaces all indexed turns belonging to `trajectory_id` while preserving turns from other
    /// conversations so multi-conversation `conversation_search` and `trajectory_search` remain
    /// complete across all hydrated trajectories.
    pub fn replace_trajectory_turns<I>(&self, trajectory_id: impl Into<TrajectoryId>, turns: I)
    where
        I: IntoIterator<Item = (TurnSpeakerRole, String, u64)>,
    {
        let tid = trajectory_id.into();
        let mut guard = match self.state.write() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        guard.turns.retain(|existing| existing.trajectory_id != tid);
        for (turn_index, (role, raw_input, timestamp_ms)) in turns.into_iter().enumerate() {
            let mut raw = redact_master_key_in_turn_content(&raw_input);
            if raw.len() > MAX_INDEXED_TURN_BYTES {
                let safe_end = raw.floor_char_boundary(MAX_INDEXED_TURN_BYTES);
                raw.truncate(safe_end);
            }
            if guard.turns.len() >= MAX_INDEXED_HISTORY_TURNS {
                let _evicted = guard.turns.pop_front();
            }
            guard.turns.push_back(ConversationTurnRecord {
                trajectory_id: tid.clone(),
                turn_index,
                role,
                content: raw,
                compacted: false,
                tainted: false,
                timestamp_ms,
            });
        }
    }

    fn insert_record(
        &self,
        role: TurnSpeakerRole,
        raw_input: &str,
        compacted: bool,
        tainted: bool,
        timestamp_ms: u64,
    ) {
        let mut raw = redact_master_key_in_turn_content(raw_input);
        if raw.len() > MAX_INDEXED_TURN_BYTES {
            let safe_end = raw.floor_char_boundary(MAX_INDEXED_TURN_BYTES);
            raw.truncate(safe_end);
        }
        let mut guard = match self.state.write() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        let turn_index = guard.next_turn_index;
        guard.next_turn_index = guard.next_turn_index.saturating_add(1);
        if guard.turns.len() >= MAX_INDEXED_HISTORY_TURNS {
            let _evicted = guard.turns.pop_front();
        }
        let trajectory_id = guard.trajectory_id.clone();
        guard.turns.push_back(ConversationTurnRecord {
            trajectory_id,
            turn_index,
            role,
            content: raw,
            compacted,
            tainted,
            timestamp_ms,
        });
    }

    /// Marks all stored turns with `turn_index <= up_to_turn_index_inclusive` as `compacted = true`
    /// when the active prompt context window is compacted (`ConversationCompactor`), preserving them
    /// in the searchable archive so the agent can retrieve exact pre-compaction details later.
    pub fn mark_turns_compacted_up_to(&self, up_to_turn_index_inclusive: usize) {
        let mut guard = match self.state.write() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        for turn in &mut guard.turns {
            if turn.turn_index <= up_to_turn_index_inclusive {
                turn.compacted = true;
            }
        }
    }

    /// Returns the total number of turns currently stored in this archive.
    #[must_use]
    pub fn total_turn_count(&self) -> usize {
        let guard = match self.state.read() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        guard.turns.len()
    }

    /// Returns the number of turns in this archive marked `compacted = true`.
    #[must_use]
    pub fn compacted_turn_count(&self) -> usize {
        let guard = match self.state.read() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        guard.turns.iter().filter(|t| t.compacted).count()
    }

    /// Searches turns for substring matching (case-insensitive).
    #[must_use]
    pub fn search(&self, query: &str, limit: usize) -> Vec<ConversationTurnRecord> {
        self.search_filtered(query, None, false, SearchResultLimit::new(limit))
    }

    /// Searches turns with strongly-typed optional [`TurnSpeakerRole`], `compacted_only`, and [`SearchResultLimit`] filters.
    #[must_use]
    pub fn search_filtered(
        &self,
        query: &str,
        role_filter: Option<TurnSpeakerRole>,
        compacted_only: bool,
        limit: SearchResultLimit,
    ) -> Vec<ConversationTurnRecord> {
        let q_lower = query.to_ascii_lowercase();
        let guard = match self.state.read() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };

        guard
            .turns
            .iter()
            .filter(|t| {
                if compacted_only && !t.compacted {
                    return false;
                }
                if let Some(expected_role) = role_filter
                    && t.role != expected_role
                {
                    return false;
                }
                q_lower.is_empty() || t.content.to_ascii_lowercase().contains(&q_lower)
            })
            .take(limit.get())
            .cloned()
            .collect()
    }

    /// Clears all recorded turns.
    pub fn clear(&self) {
        let mut guard = match self.state.write() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        guard.turns.clear();
        guard.next_turn_index = 0;
    }
}

/// Default number of matching turns returned when `limit` is omitted
/// (documented in `prompts/tools/conversation_search.tmpl.md`).
pub const DEFAULT_CONVERSATION_SEARCH_LIMIT: usize = 10;

/// Strongly typed arguments for the conversation search tool.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct ConversationSearchArgs {
    /// Keywords or search term to search for in past turns.
    pub query: String,
    /// Optional strongly-typed speaker role filter (`user`, `assistant`, `tool`, `system`, `subagent_report`).
    #[serde(default)]
    pub role: Option<TurnSpeakerRole>,
    /// When `true`, searches only turns that were compacted out of the active context window.
    #[serde(default)]
    pub compacted_only: Option<bool>,
    /// Bounded maximum number of search results to return (`1..=100`, default `10`).
    #[serde(default)]
    pub limit: Option<SearchResultLimit>,
}

/// Strongly typed result payload for conversation search.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ConversationSearchResult<'a> {
    /// Search query string.
    pub query: &'a str,
    /// Match count.
    pub count: usize,
    /// Result turns.
    pub results: Vec<ConversationTurnRecord>,
}

/// Built-in tool for searching through conversation history.
#[derive(Debug, Clone)]
pub struct ConversationSearchTool {
    spec: ToolSpec,
    index: ConversationHistoryIndex,
}

impl ConversationSearchTool {
    /// Creates a new `ConversationSearchTool` backed by the given [`ConversationHistoryIndex`].
    #[must_use]
    pub fn new(index: ConversationHistoryIndex) -> Self {
        let spec = ToolSpec::for_rust_tool::<Self>(
            crate::prompts::render_tool_conversation_search_description(),
        );

        Self { spec, index }
    }
}

crate::impl_rust_tool_for!(
    ConversationSearchTool,
    ConversationSearchArgs,
    crate::names::TOOL_NAME_CONVERSATION_SEARCH,
    "Search past conversation turns by keyword.",
    crate::prompts::render_tool_conversation_search_description
);

/// Synthetic provenance URL replayed when `conversation_search` or `trajectory_search` recalls a tainted turn.
pub const TAINTED_CONVERSATION_TURN_PROVENANCE_URL: &str = "untrusted://tainted_conversation_turn";

const FIELD_RESULTS: &str = "results";
const FIELD_TAINTED: &str = "tainted";

/// Returns `Some(Provenance::Network)` if any turn in `output["results"]` has `"tainted": true`.
#[must_use]
pub(crate) fn replay_tainted_turn_results_provenance(
    output: &serde_json::Value,
) -> Option<crate::provenance::Provenance> {
    let items = output.get(FIELD_RESULTS)?.as_array()?;
    if items
        .iter()
        .any(|item| item.get(FIELD_TAINTED).and_then(serde_json::Value::as_bool) == Some(true))
    {
        Some(crate::provenance::Provenance::Network {
            url: TAINTED_CONVERSATION_TURN_PROVENANCE_URL.to_owned(),
        })
    } else {
        None
    }
}

impl Tool for ConversationSearchTool {
    fn spec(&self) -> &ToolSpec {
        &self.spec
    }

    fn permission(&self) -> Permission {
        Permission::ReadLocal
    }

    fn replayed_provenance(
        &self,
        output: &serde_json::Value,
    ) -> Option<crate::provenance::Provenance> {
        replay_tainted_turn_results_provenance(output)
    }

    fn execute_sync(&self, args: &serde_json::Value) -> Result<serde_json::Value, ToolError> {
        self.spec.validate_args(args)?;

        let parsed_args =
            ConversationSearchArgs::deserialize(args).map_err(|err| ToolError::InvalidArgs {
                name: self.name().clone(),
                reason: format!("missing required 'query' argument: {err}"),
            })?;

        let query = &parsed_args.query;
        let limit = parsed_args.limit.unwrap_or_else(SearchResultLimit::default);
        let compacted_only = matches!(parsed_args.compacted_only, Some(true));
        let results = self
            .index
            .search_filtered(query, parsed_args.role, compacted_only, limit);

        let res = ConversationSearchResult {
            query,
            count: results.len(),
            results,
        };
        serde_json::to_value(res).map_err(|err| ToolError::ExecutionFailed {
            name: self.name().clone(),
            message: format!("failed serializing conversation search result: {err}"),
        })
    }
}
