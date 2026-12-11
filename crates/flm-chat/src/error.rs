//! Strongly typed error taxonomy for Flm Chat.

use serde::{Deserialize, Serialize};

use crate::{
    catalogue::ModelStatus,
    types::{BranchId, ConversationId, MessageId, PresetId, ToolName, TurnId},
};

/// Strongly typed errors across the chat lifecycle, persistence, attachments, and inference actors.
#[derive(Debug, thiserror::Error, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "error", content = "details", rename_all = "snake_case")]
pub enum ChatError {
    /// The target model is not in ready state to serve inference.
    #[error("model not ready: '{model}' is currently in status '{status}'")]
    ModelNotReady {
        /// Target model identifier.
        model: String,
        /// Current lifecycle status.
        status: ModelStatus,
    },

    /// Attachment payload exceeded maximum allowable size cap.
    #[error("attachment size {size} bytes exceeds maximum allowable limit of {max} bytes")]
    AttachmentTooLarge {
        /// Size of the provided attachment in bytes.
        size: usize,
        /// Maximum allowable size in bytes.
        max: usize,
    },

    /// Requested attachment blob was not found on disk.
    #[error("attachment blob not found for hash: '{hash}'")]
    AttachmentNotFound {
        /// SHA-256 hex digest of the missing attachment.
        hash: String,
    },

    /// Attempted to attach an image or raw audio modality to a model that does not support it.
    #[error("unsupported modality '{modality}' for model '{model}': {reason}")]
    UnsupportedModality {
        /// Target model identifier.
        model: String,
        /// Modality name (e.g., "image/png" or "audio/wav").
        modality: String,
        /// Explanation and remediation guidance.
        reason: String,
    },

    /// Context window limit reached.
    #[error("context full: used {used} tokens of {budget} token maximum budget")]
    ContextFull {
        /// Tokens consumed so far.
        used: u32,
        /// Maximum allowable token budget.
        budget: u32,
    },

    /// A tool invocation was denied by user or security policy.
    #[error("tool execution was denied: '{tool}'")]
    ToolDenied {
        /// The tool that was denied.
        tool: ToolName,
    },

    /// The inference backend endpoint is unreachable.
    #[error("backend unreachable at '{endpoint}': {reason}")]
    BackendUnreachable {
        /// Endpoint address.
        endpoint: String,
        /// Detailed failure reason.
        reason: String,
    },

    /// Target conversation identifier was not found in the store.
    #[error("conversation not found: '{id}'")]
    ConversationNotFound {
        /// Target conversation ID.
        id: ConversationId,
    },

    /// Target message identifier was not found.
    #[error("message not found: '{id}'")]
    MessageNotFound {
        /// Target message ID.
        id: MessageId,
    },

    /// Target node identifier was not found in conversation tree.
    #[error("tree node not found: '{id}'")]
    NodeNotFound {
        /// Target node ID.
        id: MessageId,
    },

    /// Target branch identifier was not found.
    #[error("branch not found: '{id}'")]
    BranchNotFound {
        /// Target branch ID.
        id: BranchId,
    },

    /// Generation turn was stopped or cancelled by client.
    #[error("turn cancelled: '{turn}'")]
    Cancelled {
        /// Turn ID that was cancelled.
        turn: TurnId,
    },

    /// An identifier string failed pattern validation or parsing.
    #[error("malformed ID: {details}")]
    MalformedId {
        /// Diagnostic message.
        details: String,
    },

    /// Persistence store error (e.g. index/snapshot/event log failure).
    #[error("store error: {details}")]
    Store {
        /// Diagnostic details.
        details: String,
    },

    /// Underlying filesystem IO error.
    #[error("IO error: {details}")]
    Io {
        /// Diagnostic details.
        details: String,
    },

    /// Serialization or deserialization error.
    #[error("serialization error: {details}")]
    Serialization {
        /// Diagnostic details.
        details: String,
    },

    /// Requested preset was not found.
    #[error("preset not found: '{preset}'")]
    PresetNotFound {
        /// Preset ID.
        preset: PresetId,
    },

    /// Backend generation failure.
    #[error("backend generation failure: {details}")]
    BackendError {
        /// Diagnostic details.
        details: String,
    },

    /// Decryption or cryptographic verification failed (e.g. invalid key or tampered ciphertext).
    #[error("decryption failed: {details}")]
    DecryptionFailed {
        /// Diagnostic message describing the failure.
        details: String,
    },

    /// Invalid or malformed cryptographic key.
    #[error("invalid storage key: {details}")]
    InvalidKey {
        /// Diagnostic message.
        details: String,
    },

    /// Invalid or out-of-range caller argument.
    #[error("invalid argument: {reason}")]
    InvalidArgument {
        /// Explanation of why the argument is invalid.
        reason: String,
    },

    /// Internal runtime or unexpected state error.
    #[error("internal error: {details}")]
    Internal {
        /// Diagnostic details.
        details: String,
    },

    /// Configuration parsing, validation, or persistence error.
    #[error("configuration error: {details}")]
    Config {
        /// Diagnostic details.
        details: String,
    },

    /// Jujutsu or Git workspace version control error.
    #[error("workspace VCS error: {details}")]
    Vcs {
        /// Diagnostic details.
        details: String,
    },
}

impl From<flm_vcs::VcsError> for ChatError {
    fn from(err: flm_vcs::VcsError) -> Self {
        Self::Vcs {
            details: err.to_string(),
        }
    }
}

impl From<flm_config::ConfigError> for ChatError {
    fn from(err: flm_config::ConfigError) -> Self {
        Self::Config {
            details: err.to_string(),
        }
    }
}

impl From<std::io::Error> for ChatError {
    fn from(err: std::io::Error) -> Self {
        Self::Io {
            details: err.to_string(),
        }
    }
}

impl From<serde_json::Error> for ChatError {
    fn from(err: serde_json::Error) -> Self {
        Self::Serialization {
            details: err.to_string(),
        }
    }
}

impl From<flm_agent::ToolNameError> for ChatError {
    fn from(err: flm_agent::ToolNameError) -> Self {
        Self::MalformedId {
            details: err.to_string(),
        }
    }
}

impl From<flm_agent::MalformedIdError> for ChatError {
    fn from(err: flm_agent::MalformedIdError) -> Self {
        Self::MalformedId {
            details: err.to_string(),
        }
    }
}

impl From<flm_agent::RegistryError> for ChatError {
    fn from(err: flm_agent::RegistryError) -> Self {
        Self::Internal {
            details: err.to_string(),
        }
    }
}

impl From<flm_agent::PolicyError> for ChatError {
    fn from(err: flm_agent::PolicyError) -> Self {
        Self::Internal {
            details: err.to_string(),
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl From<flm_get::HubError> for ChatError {
    fn from(err: flm_get::HubError) -> Self {
        match err {
            flm_get::HubError::InvalidRepoId { .. }
            | flm_get::HubError::InvalidUrl { .. }
            | flm_get::HubError::PathTraversal { .. } => Self::MalformedId {
                details: err.to_string(),
            },
            flm_get::HubError::Io { .. } => Self::Io {
                details: err.to_string(),
            },
            flm_get::HubError::Http { .. } | flm_get::HubError::Network { .. } => {
                Self::BackendUnreachable {
                    endpoint: flm_get::constants::DEFAULT_HF_BASE_URL.to_owned(),
                    reason: err.to_string(),
                }
            }
            _ => Self::Internal {
                details: err.to_string(),
            },
        }
    }
}
