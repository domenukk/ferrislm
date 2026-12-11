#![forbid(unsafe_code)]
//! Error type mirror for [`ChatError`] from `flm-chat`.

pub use flm_chat::ChatError;
use flm_chat::{
    catalogue::ModelStatus,
    types::{BranchId, ConversationId, MessageId, PresetId, ToolName, TurnId},
};

/// Mirror of [`ChatError`].
#[flutter_rust_bridge::frb(mirror(ChatError))]
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum _ChatError {
    /// Model is not in ready status.
    ModelNotReady {
        /// Target model identifier.
        model: String,
        /// Current model status.
        status: ModelStatus,
    },
    /// Attachment size exceeds configured limits.
    AttachmentTooLarge {
        /// Actual attachment byte size.
        size: usize,
        /// Maximum allowed byte size.
        max: usize,
    },
    /// Attachment hash was not found.
    AttachmentNotFound {
        /// Missing attachment hash.
        hash: String,
    },
    /// Attempted to attach an image or raw audio modality to a model that does not support it.
    UnsupportedModality {
        /// Target model identifier.
        model: String,
        /// Modality name.
        modality: String,
        /// Explanation and remediation guidance.
        reason: String,
    },
    /// Context window limit has been reached.
    ContextFull {
        /// Tokens used.
        used: u32,
        /// Total token budget.
        budget: u32,
    },
    /// Tool call was denied.
    ToolDenied {
        /// Denied tool name.
        tool: ToolName,
    },
    /// Backend endpoint could not be reached.
    BackendUnreachable {
        /// Target endpoint.
        endpoint: String,
        /// Failure details.
        reason: String,
    },
    /// Conversation does not exist.
    ConversationNotFound {
        /// Conversation identifier.
        id: ConversationId,
    },
    /// Message does not exist.
    MessageNotFound {
        /// Message identifier.
        id: MessageId,
    },
    /// Node does not exist.
    NodeNotFound {
        /// Node identifier.
        id: MessageId,
    },
    /// Branch does not exist.
    BranchNotFound {
        /// Branch identifier.
        id: BranchId,
    },
    /// Turn was cancelled by user request.
    Cancelled {
        /// Cancelled turn identifier.
        turn: TurnId,
    },
    /// Identifier string failed format validation.
    MalformedId {
        /// Error description.
        details: String,
    },
    /// Store persistence error.
    Store {
        /// Error description.
        details: String,
    },
    /// Input/output error.
    Io {
        /// Error description.
        details: String,
    },
    /// Serialization or deserialization error.
    Serialization {
        /// Error description.
        details: String,
    },
    /// Preset was not found.
    PresetNotFound {
        /// Missing preset identifier.
        preset: PresetId,
    },
    /// Backend inference engine failure.
    BackendError {
        /// Error description.
        details: String,
    },
    /// Key store decryption failure.
    DecryptionFailed {
        /// Error description.
        details: String,
    },
    /// Invalid encryption key.
    InvalidKey {
        /// Error description.
        details: String,
    },
    /// Invalid or out-of-range caller argument.
    InvalidArgument {
        /// Explanation of why the argument is invalid.
        reason: String,
    },
    /// Internal unexpected failure.
    Internal {
        /// Error description.
        details: String,
    },
    /// Configuration parsing, validation, or persistence error.
    Config {
        /// Diagnostic details.
        details: String,
    },
    /// Jujutsu or Git workspace version control error.
    Vcs {
        /// Diagnostic details.
        details: String,
    },
}
