//! Policy definitions for session lifecycle and prefix cache persistence.

#![forbid(unsafe_code)]

use crate::types::{SessionExecutionMode, SessionId};

/// Prefix-cache lookup and session persistence policy for ephemeral fork-only requests (`L83.B.6`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EphemeralPrefixPolicy {
    /// Whether to look up and fork the shared prefix from `RadixKvCache`.
    pub lookup_prefix_cache: bool,
    /// Whether to persist the resulting session state in `SessionRegistry`.
    pub persist_session: bool,
}

impl EphemeralPrefixPolicy {
    /// Derive the [`EphemeralPrefixPolicy`] for `(session_id, mode)` (`L83.B.6`).
    #[must_use]
    pub fn for_request(session_id: Option<&SessionId>, mode: SessionExecutionMode) -> Self {
        if let Some(sid) = session_id
            && sid.as_str().starts_with("title_gen:")
        {
            if sid.as_str().contains(":incognito") {
                return Self {
                    lookup_prefix_cache: false,
                    persist_session: false,
                };
            }
            return Self {
                lookup_prefix_cache: true,
                persist_session: false,
            };
        }
        if mode == SessionExecutionMode::Anonymous {
            Self {
                lookup_prefix_cache: false,
                persist_session: false,
            }
        } else {
            Self {
                lookup_prefix_cache: true,
                persist_session: true,
            }
        }
    }
}
