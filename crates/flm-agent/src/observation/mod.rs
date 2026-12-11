#![forbid(unsafe_code)]
//! Recallable tool observations (design §4, Layer 2).
//!
//! Middle-out truncation and compaction elision are *context* reductions, not *information*
//! reductions: the omitted bytes must remain reachable without re-executing the tool, because a
//! `shell` command, a POST, or a consumed stream cannot be replayed without duplicating its side
//! effects. [`ObservationStore`] keeps the full bytes — **together with the [`Provenance`] they
//! were produced under** — and [`ReadObservationTool`] pages or searches them back into context.
//!
//! The provenance is the security-critical half. Returning previously fetched network bytes as
//! [`Provenance::Local`] would launder untrusted content into the trusted band exactly like the
//! `web_fetch --save` → `file_read` loop, so the stored provenance is replayed verbatim on every
//! read, re-arms [`crate::provenance::TurnTaint`], and is re-quarantined by
//! [`crate::hardening::quarantine_untrusted_tool_output`].

mod recall;
mod store;
mod tool;

use std::fmt;

pub use recall::{
    ObservationMatch, RecalledSearch, RecalledWindow, search_observation, window_observation,
};
use serde::{Deserialize, Serialize};
pub use store::{ObservationStore, ObservationStoreConfig, StoredObservation};
pub use tool::{
    ReadObservationArgs, ReadObservationPayload, ReadObservationResult, ReadObservationTool,
};

use crate::{
    names::{
        OBSERVATION_MAX_REF_BYTES, TOOL_NAME_READ_OBSERVATION, TOOL_RESULT_ELIDED_MIDDLE,
        TOOL_RESULT_ELIDED_PREFIX, TOOL_RESULT_ELIDED_SUFFIX, TOOL_RESULT_RECALL_HINT_PREFIX,
        TOOL_RESULT_RECALL_HINT_REF, TOOL_RESULT_RECALL_HINT_SUFFIX,
    },
    tool::ToolError,
    types::{ToolCallId, ToolName},
};

/// Typed handle identifying one stored observation.
///
/// The handle is the [`ToolCallId`] that produced the output, which is what both the truncation
/// marker and the compaction elision placeholder already name — so no second identifier space is
/// introduced. It is validated on construction, which also makes it safe to use as a spill file
/// name (`ToolCallId` rejects path separators other than `/` and `.`, and both are rejected here).
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct ObservationRef(ToolCallId);

impl ObservationRef {
    /// Parses a caller-supplied handle.
    ///
    /// # Errors
    ///
    /// Returns [`ObservationError::MalformedRef`] when `raw` is empty, longer than
    /// [`OBSERVATION_MAX_REF_BYTES`], contains characters that are not valid in an identifier, or
    /// contains a path separator or relative path component.
    pub fn parse(raw: &str) -> Result<Self, ObservationError> {
        if raw.len() > OBSERVATION_MAX_REF_BYTES {
            return Err(ObservationError::MalformedRef {
                raw: raw.to_owned(),
                reason: format!("handle exceeds {OBSERVATION_MAX_REF_BYTES} bytes"),
            });
        }
        if raw.contains('/') || raw.contains('.') || raw.contains(':') {
            return Err(ObservationError::MalformedRef {
                raw: raw.to_owned(),
                reason: "handle must not contain '/', '.' or ':'".to_owned(),
            });
        }
        let call = ToolCallId::try_from(raw).map_err(|err| ObservationError::MalformedRef {
            raw: raw.to_owned(),
            reason: format!("{err}"),
        })?;
        Ok(Self(call))
    }

    /// Derives the handle of the observation produced by `call`.
    ///
    /// # Errors
    ///
    /// Returns [`ObservationError::MalformedRef`] under the same conditions as
    /// [`ObservationRef::parse`].
    pub fn for_call(call: &ToolCallId) -> Result<Self, ObservationError> {
        Self::parse(call.as_str())
    }

    /// Returns the [`ToolCallId`] this handle refers to.
    #[must_use]
    pub const fn call_id(&self) -> &ToolCallId {
        &self.0
    }

    /// Returns the handle as a string slice.
    #[must_use]
    pub fn as_str(&self) -> &str {
        self.0.as_str()
    }
}

impl fmt::Display for ObservationRef {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Typed failure of storing or recalling an observation.
///
/// Every variant is a loud refusal: a missing, expired, mis-scoped, or integrity-broken entry is
/// never served as an empty or partial success.
#[derive(Debug, thiserror::Error, Clone, PartialEq, Eq)]
pub enum ObservationError {
    /// The supplied handle is not a well-formed observation reference.
    #[error("malformed observation ref '{raw}': {reason}")]
    MalformedRef {
        /// Raw handle as supplied by the caller.
        raw: String,
        /// Why the handle was rejected.
        reason: String,
    },

    /// No observation is stored under this handle for this conversation.
    #[error("no observation stored for ref '{reference}' in conversation '{conversation}'")]
    NotFound {
        /// Requested handle.
        reference: String,
        /// Conversation the recall was scoped to.
        conversation: String,
    },

    /// The observation exists, but belongs to a different conversation.
    #[error(
        "observation '{reference}' belongs to another conversation and must not be recalled from '{conversation}'"
    )]
    CrossConversation {
        /// Requested handle.
        reference: String,
        /// Conversation the recall was scoped to.
        conversation: String,
    },

    /// The observation outlived its time-to-live and was dropped.
    #[error("observation '{reference}' expired {age_ms}ms after storage (ttl {ttl_ms}ms)")]
    Expired {
        /// Requested handle.
        reference: String,
        /// Age of the entry in milliseconds.
        age_ms: u64,
        /// Configured time-to-live in milliseconds.
        ttl_ms: u64,
    },

    /// The recorded SHA-256 does not match the bytes that were read back.
    #[error(
        "observation '{reference}' failed its SHA-256 integrity check (recorded {expected}, found {actual})"
    )]
    IntegrityMismatch {
        /// Requested handle.
        reference: String,
        /// Digest recorded when the observation was stored.
        expected: String,
        /// Digest computed over the bytes that were read back.
        actual: String,
    },

    /// The observation is larger than this store is allowed to retain.
    #[error("observation '{reference}' of {len} bytes exceeds the {cap} byte cap")]
    EntryTooLarge {
        /// Requested handle.
        reference: String,
        /// Size of the rejected observation in bytes.
        len: usize,
        /// Configured cap in bytes.
        cap: usize,
    },

    /// Reading or writing a spilled observation body failed.
    #[error("spill i/o failed for observation '{reference}' at '{path}': {message}")]
    Spill {
        /// Requested handle.
        reference: String,
        /// Spill file path.
        path: String,
        /// Underlying I/O error message.
        message: String,
    },

    /// The recall request itself is invalid.
    #[error("invalid recall request for observation '{reference}': {reason}")]
    InvalidRequest {
        /// Requested handle.
        reference: String,
        /// Why the request was rejected.
        reason: String,
    },

    /// A string does not parse as a tool result elision placeholder.
    #[error("malformed tool result elision marker: '{marker}'")]
    MalformedMarker {
        /// The string that failed to parse.
        marker: String,
    },
}

impl ObservationError {
    /// Converts this error into the [`ToolError`] reported to the model by `tool_name`.
    #[must_use]
    pub fn into_tool_error(self, tool_name: ToolName) -> ToolError {
        match self {
            Self::MalformedRef { .. }
            | Self::InvalidRequest { .. }
            | Self::MalformedMarker { .. } => ToolError::InvalidArgs {
                name: tool_name,
                reason: format!("{self}"),
            },
            Self::NotFound { .. } | Self::Expired { .. } => ToolError::NotFound {
                name: tool_name,
                detail: format!("{self}"),
            },
            Self::CrossConversation { .. } => ToolError::PermissionDenied {
                name: tool_name,
                permission: crate::permission::Permission::ReadLocal,
                reason: format!("{self}"),
            },
            Self::EntryTooLarge { .. } => ToolError::TooLarge {
                name: tool_name,
                detail: format!("{self}"),
            },
            Self::IntegrityMismatch { .. } | Self::Spill { .. } => ToolError::ExecutionFailed {
                name: tool_name,
                message: format!("{self}"),
            },
        }
    }
}

/// Renders the compaction placeholder that replaces an elided tool result.
///
/// The placeholder names the recall verb and the handle, so the model can page the omitted bytes
/// back in with `read_observation` instead of re-running a possibly non-idempotent tool.
#[must_use]
pub fn render_tool_result_elided_marker(call: &ToolCallId, byte_len: usize) -> String {
    format!(
        "{TOOL_RESULT_ELIDED_PREFIX}{call}{TOOL_RESULT_ELIDED_MIDDLE}{byte_len}\
{TOOL_RESULT_ELIDED_SUFFIX}{TOOL_RESULT_RECALL_HINT_PREFIX}{TOOL_NAME_READ_OBSERVATION}\
{TOOL_RESULT_RECALL_HINT_REF}{call}{TOOL_RESULT_RECALL_HINT_SUFFIX}"
    )
}

/// Extracts the observation handle named by an elision placeholder.
///
/// This is the inverse of [`render_tool_result_elided_marker`] and is what makes a
/// compaction-elided result recallable without a second mechanism.
///
/// # Errors
///
/// Returns [`ObservationError::MalformedMarker`] when `marker` is not an elision placeholder, or
/// [`ObservationError::MalformedRef`] when the handle it names is not a valid reference.
pub fn parse_elided_marker_ref(marker: &str) -> Result<ObservationRef, ObservationError> {
    let rest = marker
        .strip_prefix(TOOL_RESULT_ELIDED_PREFIX)
        .ok_or_else(|| ObservationError::MalformedMarker {
            marker: marker.to_owned(),
        })?;
    let (raw_ref, _) = rest.split_once(TOOL_RESULT_ELIDED_MIDDLE).ok_or_else(|| {
        ObservationError::MalformedMarker {
            marker: marker.to_owned(),
        }
    })?;
    ObservationRef::parse(raw_ref)
}
