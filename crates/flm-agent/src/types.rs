/// Strong newtype wrappers and identifiers for the agent runtime.
use std::{fmt, ops::Deref};

use fast_rands::Rand;
pub use flm_common::{ConfigFingerprint, ModelFingerprintParams};
use serde::{Deserialize, Serialize};

pub use crate::tools::schedule::UnixTimestampMs;

/// Maximum permitted length of a tool name in bytes.
pub const TOOL_NAME_MAX_LEN: usize = 64;

/// Minimum permitted length of a tool name in bytes.
pub const TOOL_NAME_MIN_LEN: usize = 1;

/// Placeholder name hosts use for unresolvable tool calls; a real tool may never claim it, or an
/// unresolved call would dispatch to it (`docs/agent.md` §7.4.2, exploit `X2`).
pub const RESERVED_UNKNOWN_TOOL_NAME: &str = "unknown";

/// Validates that a string matches the tool name pattern `^[a-z][a-z0-9_]{0,63}$` and is not the
/// reserved [`RESERVED_UNKNOWN_TOOL_NAME`].
#[must_use]
pub fn is_valid_tool_name(s: &str) -> bool {
    if s.len() < TOOL_NAME_MIN_LEN || s.len() > TOOL_NAME_MAX_LEN || s == RESERVED_UNKNOWN_TOOL_NAME
    {
        return false;
    }
    let bytes = s.as_bytes();
    match bytes.first() {
        Some(&b) if b.is_ascii_lowercase() => {}
        _ => return false,
    }
    for &b in bytes.iter().skip(1) {
        if !b.is_ascii_lowercase() && !b.is_ascii_digit() && b != b'_' {
            return false;
        }
    }
    true
}

/// Error returned when attempting to construct an invalid [`ToolName`].
#[derive(Debug, thiserror::Error, Clone, PartialEq, Eq)]
#[error("invalid tool name '{name}': must match ^[a-z][a-z0-9_]{{0,63}}$")]
pub struct ToolNameError {
    /// The invalid name string.
    pub name: String,
}

/// Validates that an identifier string is non-empty and contains only valid ASCII identifier characters.
///
/// Permits `a-z`, `A-Z`, `0-9`, `_`, `-`, `:`, `.`, and `/`, with no whitespace, control
/// characters, or punctuation.
#[must_use]
pub fn is_valid_id_str(s: &str) -> bool {
    !s.is_empty()
        && s.bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b':' | b'.' | b'/'))
}

/// Error returned when parsing an invalid identifier string.
#[derive(Debug, thiserror::Error, Clone, PartialEq, Eq)]
#[error(
    "malformed {kind} identifier '{value}': must contain only ASCII alphanumeric or _-:. characters"
)]
pub struct MalformedIdError {
    /// The ID type kind name (e.g. `ConversationId`).
    pub kind: &'static str,
    /// The invalid raw identifier string.
    pub value: String,
}

/// Type-safe name for tools conforming to `^[a-z][a-z0-9_]{0,63}$`.
#[derive(
    Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize, schemars::JsonSchema,
)]
pub struct ToolName(pub String);

impl ToolName {
    /// Creates a new `ToolName` without pattern validation.
    #[must_use]
    pub fn new(name: impl Into<String>) -> Self {
        Self(name.into())
    }

    /// Creates a new `ToolName` validating against `^[a-z][a-z0-9_]{0,63}$`.
    ///
    /// # Errors
    ///
    /// Returns [`ToolNameError`] if the name does not match the valid pattern.
    pub fn try_new(name: impl Into<String>) -> Result<Self, ToolNameError> {
        let s = name.into();
        if is_valid_tool_name(&s) {
            Ok(Self(s))
        } else {
            Err(ToolNameError { name: s })
        }
    }

    /// Returns a string slice of the tool name.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl Deref for ToolName {
    type Target = str;

    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl AsRef<str> for ToolName {
    fn as_ref(&self) -> &str {
        &self.0
    }
}

impl From<&str> for ToolName {
    fn from(s: &str) -> Self {
        Self(s.to_owned())
    }
}

impl From<String> for ToolName {
    fn from(s: String) -> Self {
        Self(s)
    }
}

impl fmt::Display for ToolName {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Type-safe ID for turns.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct TurnId(pub String);

impl TurnId {
    /// Creates a new turn ID.
    #[must_use]
    pub fn new(id: impl Into<String>) -> Self {
        Self(id.into())
    }

    /// Accesses the underlying string slice.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl Deref for TurnId {
    type Target = str;

    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl AsRef<str> for TurnId {
    fn as_ref(&self) -> &str {
        &self.0
    }
}

impl TryFrom<&str> for TurnId {
    type Error = MalformedIdError;

    fn try_from(s: &str) -> Result<Self, Self::Error> {
        if is_valid_id_str(s) {
            Ok(Self(s.to_owned()))
        } else {
            Err(MalformedIdError {
                kind: "TurnId",
                value: s.to_owned(),
            })
        }
    }
}

impl TryFrom<String> for TurnId {
    type Error = MalformedIdError;

    fn try_from(s: String) -> Result<Self, Self::Error> {
        if is_valid_id_str(&s) {
            Ok(Self(s))
        } else {
            Err(MalformedIdError {
                kind: "TurnId",
                value: s,
            })
        }
    }
}

impl fmt::Display for TurnId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Type-safe ID for tool calls.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct ToolCallId(pub String);

impl ToolCallId {
    /// Creates a new tool call ID.
    #[must_use]
    pub fn new(id: impl Into<String>) -> Self {
        Self(id.into())
    }

    /// Accesses the underlying string slice.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }

    /// Generates a random tool call ID (`L73.A.1`).
    #[must_use]
    pub fn generate() -> Self {
        Self(format!(
            "call_{:016x}",
            fast_rands::RomuDuoJrRand::new().next()
        ))
    }
}

impl Deref for ToolCallId {
    type Target = str;

    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl AsRef<str> for ToolCallId {
    fn as_ref(&self) -> &str {
        &self.0
    }
}

impl TryFrom<&str> for ToolCallId {
    type Error = MalformedIdError;

    fn try_from(s: &str) -> Result<Self, Self::Error> {
        if is_valid_id_str(s) {
            Ok(Self(s.to_owned()))
        } else {
            Err(MalformedIdError {
                kind: "ToolCallId",
                value: s.to_owned(),
            })
        }
    }
}

impl TryFrom<String> for ToolCallId {
    type Error = MalformedIdError;

    fn try_from(s: String) -> Result<Self, Self::Error> {
        if is_valid_id_str(&s) {
            Ok(Self(s))
        } else {
            Err(MalformedIdError {
                kind: "ToolCallId",
                value: s,
            })
        }
    }
}

impl fmt::Display for ToolCallId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Type-safe ID for messages.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct MessageId(pub String);

impl MessageId {
    /// Creates a new message ID.
    #[must_use]
    pub fn new(id: impl Into<String>) -> Self {
        Self(id.into())
    }

    /// Accesses the underlying string slice.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl Deref for MessageId {
    type Target = str;

    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl AsRef<str> for MessageId {
    fn as_ref(&self) -> &str {
        &self.0
    }
}

impl TryFrom<&str> for MessageId {
    type Error = MalformedIdError;

    fn try_from(s: &str) -> Result<Self, Self::Error> {
        if is_valid_id_str(s) {
            Ok(Self(s.to_owned()))
        } else {
            Err(MalformedIdError {
                kind: "MessageId",
                value: s.to_owned(),
            })
        }
    }
}

impl TryFrom<String> for MessageId {
    type Error = MalformedIdError;

    fn try_from(s: String) -> Result<Self, Self::Error> {
        if is_valid_id_str(&s) {
            Ok(Self(s))
        } else {
            Err(MalformedIdError {
                kind: "MessageId",
                value: s,
            })
        }
    }
}

impl fmt::Display for MessageId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Type-safe ID for conversations.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct ConversationId(pub String);

impl ConversationId {
    /// Creates a new conversation ID.
    #[must_use]
    pub fn new(id: impl Into<String>) -> Self {
        Self(id.into())
    }

    /// Accesses the underlying string slice.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl Deref for ConversationId {
    type Target = str;

    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl AsRef<str> for ConversationId {
    fn as_ref(&self) -> &str {
        &self.0
    }
}

impl TryFrom<&str> for ConversationId {
    type Error = MalformedIdError;

    fn try_from(s: &str) -> Result<Self, Self::Error> {
        if is_valid_id_str(s) {
            Ok(Self(s.to_owned()))
        } else {
            Err(MalformedIdError {
                kind: "ConversationId",
                value: s.to_owned(),
            })
        }
    }
}

impl TryFrom<String> for ConversationId {
    type Error = MalformedIdError;

    fn try_from(s: String) -> Result<Self, Self::Error> {
        if is_valid_id_str(&s) {
            Ok(Self(s))
        } else {
            Err(MalformedIdError {
                kind: "ConversationId",
                value: s,
            })
        }
    }
}

impl fmt::Display for ConversationId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Type-safe ID for approvals.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct ApprovalId(pub String);

impl ApprovalId {
    /// Creates a new approval ID.
    #[must_use]
    pub fn new(id: impl Into<String>) -> Self {
        Self(id.into())
    }

    /// Accesses the underlying string slice.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl Deref for ApprovalId {
    type Target = str;

    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl AsRef<str> for ApprovalId {
    fn as_ref(&self) -> &str {
        &self.0
    }
}

impl TryFrom<&str> for ApprovalId {
    type Error = MalformedIdError;

    fn try_from(s: &str) -> Result<Self, Self::Error> {
        if is_valid_id_str(s) {
            Ok(Self(s.to_owned()))
        } else {
            Err(MalformedIdError {
                kind: "ApprovalId",
                value: s.to_owned(),
            })
        }
    }
}

impl TryFrom<String> for ApprovalId {
    type Error = MalformedIdError;

    fn try_from(s: String) -> Result<Self, Self::Error> {
        if is_valid_id_str(&s) {
            Ok(Self(s))
        } else {
            Err(MalformedIdError {
                kind: "ApprovalId",
                value: s,
            })
        }
    }
}

impl fmt::Display for ApprovalId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Type-safe wrapper for token counts.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct TokenCount(pub u32);

impl TokenCount {
    /// Creates a new token count.
    #[must_use]
    pub const fn new(count: u32) -> Self {
        Self(count)
    }

    /// Accesses the raw integer token count.
    #[must_use]
    pub const fn get(self) -> u32 {
        self.0
    }

    /// Accesses token count converted to usize.
    #[must_use]
    pub const fn as_usize(self) -> usize {
        self.0 as usize
    }
}

impl fmt::Display for TokenCount {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

/// Type-safe ID for durable tasks.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct TaskId(pub String);

impl TaskId {
    /// Creates a new task ID.
    #[must_use]
    pub fn new(id: impl Into<String>) -> Self {
        Self(id.into())
    }

    /// Generates a new unique task ID with standard prefix.
    #[must_use]
    pub fn generate() -> Self {
        Self(format!("task_{}", fast_rands::RomuDuoJrRand::new().next()))
    }

    /// Accesses the underlying string slice.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl Deref for TaskId {
    type Target = str;

    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl AsRef<str> for TaskId {
    fn as_ref(&self) -> &str {
        &self.0
    }
}

impl From<&str> for TaskId {
    fn from(s: &str) -> Self {
        Self(s.to_owned())
    }
}

impl From<String> for TaskId {
    fn from(s: String) -> Self {
        Self(s)
    }
}

impl fmt::Display for TaskId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Type-safe ID for models.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct ModelId(pub String);

impl ModelId {
    /// Creates a new model ID.
    #[must_use]
    pub fn new(id: impl Into<String>) -> Self {
        Self(id.into())
    }

    /// Accesses the underlying string slice.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl Deref for ModelId {
    type Target = str;

    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl AsRef<str> for ModelId {
    fn as_ref(&self) -> &str {
        &self.0
    }
}

impl From<&str> for ModelId {
    fn from(s: &str) -> Self {
        Self(s.to_owned())
    }
}

impl From<String> for ModelId {
    fn from(s: String) -> Self {
        Self(s)
    }
}

impl fmt::Display for ModelId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Strong newtype for branch identifiers within a conversation tree.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct BranchId(pub String);

impl BranchId {
    /// Creates a new branch identifier.
    #[must_use]
    pub fn new(id: impl Into<String>) -> Self {
        Self(id.into())
    }

    /// Generates a new random branch identifier.
    #[must_use]
    pub fn generate() -> Self {
        Self(format!(
            "branch_{:016x}",
            fast_rands::RomuDuoJrRand::new().next()
        ))
    }

    /// Accesses the underlying string slice.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl Deref for BranchId {
    type Target = str;

    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl AsRef<str> for BranchId {
    fn as_ref(&self) -> &str {
        &self.0
    }
}

impl TryFrom<&str> for BranchId {
    type Error = MalformedIdError;

    fn try_from(s: &str) -> Result<Self, Self::Error> {
        if is_valid_id_str(s) {
            Ok(Self(s.to_owned()))
        } else {
            Err(MalformedIdError {
                kind: "BranchId",
                value: s.to_owned(),
            })
        }
    }
}

impl TryFrom<String> for BranchId {
    type Error = MalformedIdError;

    fn try_from(s: String) -> Result<Self, Self::Error> {
        if is_valid_id_str(&s) {
            Ok(Self(s))
        } else {
            Err(MalformedIdError {
                kind: "BranchId",
                value: s,
            })
        }
    }
}

impl fmt::Display for BranchId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Strongly-typed unique inference session identifier (`docs/design/serve.md` §16.4.7).
///
/// Scoped by `(ConversationId, BranchId, ConfigFingerprint)` to enforce the
/// extension-only invariant across conversation forks, model changes, and settings changes.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct SessionId(pub String);

impl SessionId {
    /// Construct a new strongly-typed `SessionId`.
    #[must_use]
    pub fn new(id: impl Into<String>) -> Self {
        Self(id.into())
    }

    /// Construct a strongly-typed `SessionId` strictly scoped by `(ConversationId, BranchId, ConfigFingerprint)`
    /// (`docs/design/serve.md` §16.4.7 extension-only invariant).
    #[must_use]
    pub fn scoped(
        conv_id: &ConversationId,
        branch_id: &BranchId,
        fingerprint: &ConfigFingerprint,
    ) -> Self {
        Self(format!(
            "{}:{}:{:016x}",
            conv_id.as_str(),
            branch_id.as_str(),
            fingerprint.get()
        ))
    }

    /// Construct a `SessionId` from composite string parts.
    #[must_use]
    pub fn from_parts(conv_id: &str, branch_id: &str, fingerprint_hex: &str) -> Self {
        Self(format!("{conv_id}:{branch_id}:{fingerprint_hex}"))
    }

    /// Access the underlying string slice.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl Deref for SessionId {
    type Target = str;

    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl AsRef<str> for SessionId {
    fn as_ref(&self) -> &str {
        &self.0
    }
}

impl TryFrom<&str> for SessionId {
    type Error = MalformedIdError;

    fn try_from(s: &str) -> Result<Self, Self::Error> {
        if is_valid_id_str(s) {
            Ok(Self(s.to_owned()))
        } else {
            Err(MalformedIdError {
                kind: "SessionId",
                value: s.to_owned(),
            })
        }
    }
}

impl TryFrom<String> for SessionId {
    type Error = MalformedIdError;

    fn try_from(s: String) -> Result<Self, Self::Error> {
        if is_valid_id_str(&s) {
            Ok(Self(s))
        } else {
            Err(MalformedIdError {
                kind: "SessionId",
                value: s,
            })
        }
    }
}

impl fmt::Display for SessionId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Cryptographically signed Anthropic extended-thinking block (`thinking` + `signature`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AnthropicSignedThinkingBlock {
    /// Verbatim thinking text emitted in `thinking_delta` frames.
    pub thinking: String,
    /// Verbatim cryptographic signature emitted in `signature_delta` frames.
    pub signature: String,
}

/// Ordered Anthropic reasoning block (`thinking` or `redacted_thinking`) preserved in exact `content_block` index order.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum AnthropicReasoningBlock {
    /// Signed extended-thinking block (`thinking` + `signature`).
    Thinking {
        /// Verbatim thinking text emitted in `thinking_delta` frames.
        thinking: String,
        /// Verbatim cryptographic signature emitted in `signature_delta` frames.
        signature: String,
    },
    /// Opaque encrypted `redacted_thinking` block.
    RedactedThinking {
        /// Opaque encrypted payload returned by Anthropic.
        data: String,
    },
}

/// Google Gemini `thoughtSignature` bound to a specific streamed `functionCall` part.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GeminiCallThoughtSignature {
    /// Optional tool call ID if present.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub call_id: Option<String>,
    /// Tool / function name.
    pub tool_name: String,
    /// 0-based `functionCall` index within the assistant step.
    pub call_index: usize,
    /// Verbatim `thoughtSignature` token returned by Gemini.
    pub thought_signature: String,
}

/// Provider-specific signed or redacted thinking metadata preserved across multi-step tool turns.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
pub struct ProviderReasoningMeta {
    /// Ordered Anthropic `thinking` and `redacted_thinking` blocks in exact SSE `content_block` index order.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub anthropic_reasoning_blocks: Vec<AnthropicReasoningBlock>,
    /// Legacy signed Anthropic `thinking` blocks retained only for backward-compatible deserialization.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub anthropic_thinking_blocks: Vec<AnthropicSignedThinkingBlock>,
    /// Legacy opaque Anthropic `redacted_thinking` blocks retained only for backward-compatible deserialization.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub anthropic_redacted_thinking: Vec<String>,
    /// Google Gemini `thoughtSignature` attached to a `thought: true` part.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gemini_thought_signature: Option<String>,
    /// Google Gemini `thoughtSignature` values attached to `functionCall` parts.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub gemini_call_thought_signatures: Vec<GeminiCallThoughtSignature>,
}

impl ProviderReasoningMeta {
    /// Returns `true` when no signed or redacted provider metadata was captured.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.anthropic_reasoning_blocks.is_empty()
            && self.anthropic_thinking_blocks.is_empty()
            && self.anthropic_redacted_thinking.is_empty()
            && self.gemini_thought_signature.is_none()
            && self.gemini_call_thought_signatures.is_empty()
    }

    /// Iterates Anthropic reasoning blocks in exact replay order, falling back to legacy split vectors if needed.
    #[must_use]
    pub fn ordered_anthropic_blocks(&self) -> Vec<AnthropicReasoningBlock> {
        if !self.anthropic_reasoning_blocks.is_empty() {
            return self.anthropic_reasoning_blocks.clone();
        }
        let mut out = Vec::with_capacity(
            self.anthropic_thinking_blocks.len() + self.anthropic_redacted_thinking.len(),
        );
        for signed in &self.anthropic_thinking_blocks {
            if !signed.signature.is_empty() {
                out.push(AnthropicReasoningBlock::Thinking {
                    thinking: signed.thinking.clone(),
                    signature: signed.signature.clone(),
                });
            }
        }
        for redacted in &self.anthropic_redacted_thinking {
            if !redacted.is_empty() {
                out.push(AnthropicReasoningBlock::RedactedThinking {
                    data: redacted.clone(),
                });
            }
        }
        out
    }
}

const MAX_MESSAGE_PROVIDER_META_ENTRIES: usize = 1024;
const MAX_STEP_HANDOFF_META_ENTRIES: usize = 512;

static NEXT_STEP_HANDOFF_SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

std::thread_local! {
    #[cfg_attr(target_os = "android", expect(clippy::missing_const_for_thread_local, reason = "rust-clippy#13422: std::thread_local! os::Storage false-positive on const init"))]
    static ACTIVE_STEP_HANDOFF_KEY: std::cell::RefCell<Option<String>> = const { std::cell::RefCell::new(None) };
}

struct StepHandoffPollGuard {
    prev: Option<String>,
}

impl Drop for StepHandoffPollGuard {
    fn drop(&mut self) {
        let prev = self.prev.take();
        ACTIVE_STEP_HANDOFF_KEY.with(|slot| {
            *slot.borrow_mut() = prev;
        });
    }
}

/// Future wrapper propagating a unique per-step handoff key across `.await` poll points.
pub struct StepHandoffScopeFuture<F> {
    handoff_key: String,
    inner: F,
}

impl<F> fmt::Debug for StepHandoffScopeFuture<F> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("StepHandoffScopeFuture")
            .field("handoff_key", &self.handoff_key)
            .finish_non_exhaustive()
    }
}

impl<F: Future + Unpin> Future for StepHandoffScopeFuture<F> {
    type Output = F::Output;

    fn poll(
        mut self: std::pin::Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
    ) -> std::task::Poll<Self::Output> {
        let key_copy = self.handoff_key.clone();
        let prev = ACTIVE_STEP_HANDOFF_KEY.with(|slot| slot.borrow_mut().replace(key_copy));
        let guard = StepHandoffPollGuard { prev };
        let poll_res = std::pin::Pin::new(&mut self.inner).poll(cx);
        drop(guard);
        poll_res
    }
}

/// Mints a globally unique monotonic per-step handoff key (`step_handoff_<seq>`).
#[must_use]
pub fn next_step_handoff_key() -> String {
    let seq = NEXT_STEP_HANDOFF_SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    format!("step_handoff_{seq}")
}

/// Scopes `fut` (`backend.generate(req)`) to `handoff_key` so concurrent anonymous/incognito runs never collide.
pub fn with_step_handoff_key<F: Future + Unpin>(
    handoff_key: &str,
    fut: F,
) -> StepHandoffScopeFuture<F> {
    StepHandoffScopeFuture {
        handoff_key: handoff_key.to_owned(),
        inner: fut,
    }
}

/// Returns the active scoped handoff key if polled inside [`with_step_handoff_key`], or mints a fresh unique key.
#[must_use]
pub fn active_or_new_step_handoff_key() -> String {
    ACTIVE_STEP_HANDOFF_KEY
        .with(|slot| slot.borrow().clone())
        .unwrap_or_else(next_step_handoff_key)
}

#[derive(Default)]
struct BoundedMetaMap {
    order: std::collections::VecDeque<String>,
    entries: std::collections::HashMap<String, ProviderReasoningMeta>,
}

impl BoundedMetaMap {
    fn insert_bounded(&mut self, key: String, meta: ProviderReasoningMeta, cap: usize) {
        if meta.is_empty() {
            return;
        }
        if !self.entries.contains_key(&key) {
            while self.order.len() >= cap {
                if let Some(evicted) = self.order.pop_front() {
                    self.entries.remove(&evicted);
                } else {
                    break;
                }
            }
            self.order.push_back(key.clone());
        }
        self.entries.insert(key, meta);
    }

    fn get_cloned(&self, key: &str) -> Option<ProviderReasoningMeta> {
        self.entries.get(key).cloned()
    }

    fn remove_key(&mut self, key: &str) -> Option<ProviderReasoningMeta> {
        let removed = self.entries.remove(key);
        if removed.is_some() {
            self.order.retain(|k| k != key);
        }
        removed
    }
}

fn message_provider_meta_registry() -> &'static std::sync::Mutex<BoundedMetaMap> {
    static REGISTRY: std::sync::OnceLock<std::sync::Mutex<BoundedMetaMap>> =
        std::sync::OnceLock::new();
    REGISTRY.get_or_init(|| std::sync::Mutex::new(BoundedMetaMap::default()))
}

fn step_handoff_meta_registry() -> &'static std::sync::Mutex<BoundedMetaMap> {
    static HANDOFF: std::sync::OnceLock<std::sync::Mutex<BoundedMetaMap>> =
        std::sync::OnceLock::new();
    HANDOFF.get_or_init(|| std::sync::Mutex::new(BoundedMetaMap::default()))
}

/// Associates [`ProviderReasoningMeta`] with `message_id` in the bounded in-memory sideband registry.
pub fn record_message_provider_meta(message_id: &MessageId, meta: ProviderReasoningMeta) {
    if meta.is_empty() || message_id.as_str().is_empty() {
        return;
    }
    let mut guard = message_provider_meta_registry()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    guard.insert_bounded(
        message_id.as_str().to_owned(),
        meta,
        MAX_MESSAGE_PROVIDER_META_ENTRIES,
    );
}

/// Looks up [`ProviderReasoningMeta`] previously recorded for `message_id`.
#[must_use]
pub fn lookup_message_provider_meta(message_id: &MessageId) -> Option<ProviderReasoningMeta> {
    let guard = message_provider_meta_registry()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    guard.get_cloned(message_id.as_str())
}

/// Resolves [`ProviderReasoningMeta`] directly from `msg.meta.provider_reasoning_meta`, falling back to `lookup_message_provider_meta`.
#[must_use]
pub fn resolve_message_provider_meta(
    msg: &crate::message::Message,
) -> Option<ProviderReasoningMeta> {
    msg.meta
        .provider_reasoning_meta
        .as_deref()
        .filter(|m| !m.is_empty())
        .cloned()
        .or_else(|| lookup_message_provider_meta(&msg.id))
}

/// Mints a unique monotonic per-step handoff key (`step_handoff_<seq>`).
#[must_use]
pub fn compute_step_handoff_key(
    _session_id: Option<&SessionId>,
    _last_message_id: Option<&MessageId>,
    _message_count: usize,
) -> String {
    next_step_handoff_key()
}

/// Stores [`ProviderReasoningMeta`] captured at the end of a streamed generation step for caller pickup.
pub fn record_step_provider_meta(handoff_key: &str, meta: ProviderReasoningMeta) {
    if meta.is_empty() || handoff_key.is_empty() {
        return;
    }
    let mut guard = step_handoff_meta_registry()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    guard.insert_bounded(handoff_key.to_owned(), meta, MAX_STEP_HANDOFF_META_ENTRIES);
}

/// Takes and removes [`ProviderReasoningMeta`] recorded for `handoff_key`, if present.
#[must_use]
pub fn take_step_provider_meta(handoff_key: &str) -> Option<ProviderReasoningMeta> {
    let mut guard = step_handoff_meta_registry()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    guard.remove_key(handoff_key)
}

#[derive(Deserialize)]
struct ExplicitToolCallIdProbe {
    #[serde(default)]
    id: Option<String>,
}

/// Extracts optional provider-assigned `ToolCallId`s from `<tool_call>{...}</tool_call>` blocks
/// outside Markdown fenced code blocks, inline backtick spans, and `<think>...</think>` blocks.
#[must_use]
pub fn extract_explicit_tool_call_ids(text: &str) -> Vec<Option<ToolCallId>> {
    let mut out = Vec::new();
    let mut collect_body = |raw_block: &str| {
        let extracted = match serde_json::from_str::<ExplicitToolCallIdProbe>(raw_block.trim()) {
            Ok(probe) => probe
                .id
                .map(|s| s.trim().to_owned())
                .filter(|s| !s.is_empty())
                .map(ToolCallId::new),
            Err(err) => {
                tracing::trace!(error = %err, "tool_call block was not JSON");
                None
            }
        };
        out.push(extracted);
    };
    drop(crate::sdk::remote_wire::scan_markdown_safe_xml_tool_calls(
        text,
        true,
        Some(&mut collect_body),
    ));
    out
}
