#![forbid(unsafe_code)]
//! Recallable `(Vec<u8>, Provenance)` observation storage helpers, `SpillDisposition` visible
//! degradation, `/plan` read-only capability gating, and marker-first truncation (`L83.C.1`).

use std::{
    collections::HashMap,
    sync::{Arc, OnceLock, RwLock},
};

use serde::{Deserialize, Serialize};

use crate::{
    names::{
        OBSERVATION_RECORD_MIN_BYTES, TOOL_NAME_BOOKMARK_ADD, TOOL_NAME_BOOKMARK_LIST,
        TOOL_NAME_CALCULATOR, TOOL_NAME_CODESEARCH, TOOL_NAME_CONVERSATION_SEARCH,
        TOOL_NAME_DISCOVER_TOOLS, TOOL_NAME_FILE_READ, TOOL_NAME_FIND_FILES, TOOL_NAME_FS_STAT,
        TOOL_NAME_GLOB, TOOL_NAME_GREP, TOOL_NAME_LIST_DIR, TOOL_NAME_READ_FILE,
        TOOL_NAME_READ_OBSERVATION, TOOL_NAME_READ_SKILL, TOOL_NAME_SEARCH_FILES,
        TOOL_NAME_VCS_BLAME, TOOL_NAME_VCS_DIFF, TOOL_NAME_VCS_LOG, TOOL_NAME_VCS_STATUS,
        TOOL_NAME_WEBVIEW_INSPECT,
    },
    observation::{ObservationError, ObservationRef, ObservationStore},
    permission::Permission,
    provenance::Provenance,
    tools::{TOOL_NAME_TODOREAD, advisor::TOOL_NAME_CONSULT_ADVISOR},
    types::{ConversationId, ToolCallId},
};

/// URL scheme prefix tagging untrusted MCP tool outputs inside [`Provenance::Network`] (`L83.C.1`).
pub const MCP_PROVENANCE_URL_PREFIX: &str = "mcp://";

/// Constructs an untrusted MCP [`Provenance`] tag for an external MCP tool invocation (`L83.C.1`).
#[must_use]
pub fn untrusted_mcp_provenance(tool_name: &str) -> Provenance {
    Provenance::Network {
        url: format!("{MCP_PROVENANCE_URL_PREFIX}{tool_name}"),
    }
}

/// Returns `true` if `provenance` originated from an untrusted external MCP tool (`L83.C.1`).
#[must_use]
pub fn is_untrusted_mcp_provenance(provenance: &Provenance) -> bool {
    provenance.is_untrusted_mcp()
        || provenance
            .network_url()
            .is_some_and(|url| url.starts_with(MCP_PROVENANCE_URL_PREFIX))
}

/// Read-only capability gate (`CapabilitySet::READ_ONLY`) enforced during `/plan` mode
/// ([`crate::config::SessionExecutionMode::PlanReadOnly`]) (`L78.D.2`, `L83.C.1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PlanCapabilitySet {
    allowed_tools: &'static [&'static str],
}

impl PlanCapabilitySet {
    /// Canonical `/plan` read-only capability set (`CapabilitySet::READ_ONLY`), explicitly
    /// including `read_observation` and canonical read-only/pure aliases (`L83.C.1`).
    pub const READ_ONLY: Self = Self {
        allowed_tools: &[
            TOOL_NAME_FILE_READ,
            TOOL_NAME_READ_FILE,
            TOOL_NAME_LIST_DIR,
            TOOL_NAME_SEARCH_FILES,
            TOOL_NAME_GREP,
            TOOL_NAME_FIND_FILES,
            TOOL_NAME_GLOB,
            TOOL_NAME_FS_STAT,
            TOOL_NAME_CODESEARCH,
            TOOL_NAME_TODOREAD,
            TOOL_NAME_VCS_STATUS,
            TOOL_NAME_VCS_DIFF,
            TOOL_NAME_VCS_LOG,
            TOOL_NAME_VCS_BLAME,
            TOOL_NAME_READ_SKILL,
            TOOL_NAME_DISCOVER_TOOLS,
            TOOL_NAME_CALCULATOR,
            TOOL_NAME_WEBVIEW_INSPECT,
            TOOL_NAME_CONSULT_ADVISOR,
            TOOL_NAME_BOOKMARK_ADD,
            TOOL_NAME_BOOKMARK_LIST,
            TOOL_NAME_CONVERSATION_SEARCH,
            TOOL_NAME_READ_OBSERVATION,
        ],
    };

    /// Returns the canonical slice of read-only tool names allowed during `/plan` mode.
    #[must_use]
    pub const fn allowed_tools(&self) -> &'static [&'static str] {
        self.allowed_tools
    }

    /// Returns `true` if `permission` is permitted under this read-only capability set (`L83.C.1`).
    #[must_use]
    pub const fn contains(&self, permission: Permission) -> bool {
        matches!(permission, Permission::Pure | Permission::ReadLocal)
    }

    /// Returns `true` if `tool_name` with `permission` is permitted during `/plan` mode (`L83.C.1`).
    #[must_use]
    pub fn allows_tool(&self, tool_name: &str, permission: Permission) -> bool {
        self.contains(permission) && self.allowed_tools.contains(&tool_name)
    }
}

/// Disposition of attempting to persist/record an observation body into [`ObservationStore`] (`L83.C.1`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum SpillDisposition {
    /// No disk spill directory was configured (or session is `Anonymous`); retained in RAM if within bounds.
    NotConfigured,
    /// Observation body was recorded/spilled under `reference` and is recallable via `read_observation`.
    Spilled {
        /// Recall handle (`ToolCallId`) registered in [`ObservationStore`].
        reference: String,
    },
    /// Recording or disk spill I/O failed; truncation marker degrades visibly with the failure reason.
    Failed {
        /// Human-readable reason explaining why spill/recording failed.
        reason: String,
    },
}

impl SpillDisposition {
    /// Renders the diagnostic clause embedded inside a truncation marker (`L83.C.1`).
    #[must_use]
    pub fn marker_clause(&self) -> String {
        match self {
            Self::NotConfigured => "; spill=not_configured".to_owned(),
            Self::Spilled { reference } => {
                format!("; recall via read_observation(ref=\"{reference}\")")
            }
            Self::Failed { reason } => format!("; spill_failed: {reason}"),
        }
    }
}

type ByteProvenanceKey = (ConversationId, ToolCallId);
type ByteProvenanceMap = HashMap<ByteProvenanceKey, (Vec<u8>, Provenance)>;

/// Maximum retained entries in [`ByteProvenanceRegistry`] before FIFO eviction.
pub const MAX_BYTE_PROVENANCE_ENTRIES: usize = 256;
/// Maximum retained byte payload size per entry in [`ByteProvenanceRegistry`] (4 MiB).
pub const MAX_BYTE_PROVENANCE_ENTRY_BYTES: usize = 4 * 1024 * 1024;

#[derive(Debug, Default)]
struct BoundedByteProvenanceInner {
    order: std::collections::VecDeque<ByteProvenanceKey>,
    map: ByteProvenanceMap,
}

/// Raw byte + provenance store (`(Vec<u8>, Provenance)`) keyed by `(ConversationId, ToolCallId)` (`L83.C.1`).
///
/// Preserves the exact `(Vec<u8>, Provenance)` tuple (`Provenance::Network`, `UntrustedMcp`,
/// `Provenance::Local`) alongside [`ObservationStore`] so `read_observation` always replays the
/// originating tool's taint and never launders network/MCP payloads into `Provenance::Local`.
#[derive(Debug, Clone, Default)]
pub struct ByteProvenanceRegistry {
    entries: Arc<RwLock<BoundedByteProvenanceInner>>,
}

impl ByteProvenanceRegistry {
    /// Creates an empty `(Vec<u8>, Provenance)` registry.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Records `(bytes, provenance)` for `(conversation, call)` with bounded FIFO eviction.
    pub fn insert(
        &self,
        conversation: &ConversationId,
        call: &ToolCallId,
        bytes: Vec<u8>,
        provenance: Provenance,
    ) {
        if bytes.len() > MAX_BYTE_PROVENANCE_ENTRY_BYTES {
            return;
        }
        let key = (conversation.clone(), call.clone());
        let mut guard = match self.entries.write() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        if !guard.map.contains_key(&key) {
            while guard.order.len() >= MAX_BYTE_PROVENANCE_ENTRIES {
                if let Some(oldest) = guard.order.pop_front() {
                    guard.map.remove(&oldest);
                } else {
                    break;
                }
            }
            guard.order.push_back(key.clone());
        }
        guard.map.insert(key, (bytes, provenance));
    }

    /// Retrieves `(Vec<u8>, Provenance)` for `(conversation, call)`.
    #[must_use]
    pub fn get(
        &self,
        conversation: &ConversationId,
        call: &ToolCallId,
    ) -> Option<(Vec<u8>, Provenance)> {
        let guard = match self.entries.read() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        guard
            .map
            .get(&(conversation.clone(), call.clone()))
            .cloned()
    }
}

/// Returns the shared process-wide [`ByteProvenanceRegistry`] backing [`ObservationStore`] (`L83.C.1`).
#[must_use]
pub fn global_byte_provenance_registry() -> &'static ByteProvenanceRegistry {
    static REGISTRY: OnceLock<ByteProvenanceRegistry> = OnceLock::new();
    REGISTRY.get_or_init(ByteProvenanceRegistry::new)
}

/// Records `rendered` and its `provenance` into `store` and [`global_byte_provenance_registry`],
/// returning the resulting [`SpillDisposition`] (`L83.C.1`).
#[must_use]
pub fn record_with_spill_disposition(
    store: &ObservationStore,
    conv_id: Option<&ConversationId>,
    call_id: &ToolCallId,
    rendered: &str,
    provenance: &Provenance,
) -> SpillDisposition {
    if rendered.len() < OBSERVATION_RECORD_MIN_BYTES {
        return SpillDisposition::NotConfigured;
    }
    let conversation = conv_id.unwrap_or_else(|| store.scope());
    match store.record(conversation, call_id, rendered, provenance.clone()) {
        Ok(reference) => {
            global_byte_provenance_registry().insert(
                conversation,
                call_id,
                rendered.as_bytes().to_vec(),
                provenance.clone(),
            );
            SpillDisposition::Spilled {
                reference: reference.to_string(),
            }
        }
        Err(err) => {
            tracing::warn!(error = %err, "failed to record recallable observation");
            SpillDisposition::Failed {
                reason: err.to_string(),
            }
        }
    }
}

/// Recalls `(Vec<u8>, Provenance)` from `store` and [`global_byte_provenance_registry`] for
/// `reference` in `store.scope` (`L83.C.1`).
///
/// # Errors
/// Propagates [`ObservationError`] if the entry is missing, expired, cross-conversation, or corrupt.
pub fn load_bytes_and_provenance_in_scope(
    store: &ObservationStore,
    reference: &ObservationRef,
) -> Result<(Vec<u8>, Provenance), ObservationError> {
    let stored = store.load_in_scope(reference)?;
    if let Some((raw_bytes, orig_prov)) =
        global_byte_provenance_registry().get(store.scope(), reference.call_id())
        && raw_bytes.len() == stored.text.len()
    {
        return Ok((raw_bytes, orig_prov));
    }
    Ok((stored.text.into_bytes(), stored.provenance))
}

/// Truncates `s` to `max_bytes` with **marker-first priority**, 60% head / 40% tail middle-out
/// preservation, and visible [`SpillDisposition`] degradation (`L83.C.1`).
///
/// When `s.len > max_bytes`, the truncation marker (`\n[truncated N bytes; ...]`) is constructed
/// first. If `max_bytes` is smaller than or equal to the marker length, the marker takes priority
/// so the caller always sees the truncation and spill disposition rather than silently dropping it.
#[must_use]
pub fn truncate_tool_result_with_disposition(
    s: &str,
    max_bytes: usize,
    disposition: &SpillDisposition,
) -> (String, bool, usize) {
    if s.len() <= max_bytes {
        return (s.to_owned(), false, 0);
    }

    let clause = disposition.marker_clause();
    // Reserve marker budget first under marker-first priority when max_bytes is small.
    let tentative_marker = format!("\n[truncated {} bytes]{clause}\n", s.len());
    let content_budget = max_bytes.saturating_sub(tentative_marker.len());

    let head_budget = if content_budget == 1 {
        1
    } else {
        (content_budget * 3).div_euclid(5)
    };
    let tail_budget = content_budget.saturating_sub(head_budget);

    let mut head_end = head_budget.min(s.len());
    while head_end > 0 && !s.is_char_boundary(head_end) {
        head_end = head_end.saturating_sub(1);
    }

    let mut tail_start = s.len().saturating_sub(tail_budget).max(head_end);
    while tail_start < s.len() && !s.is_char_boundary(tail_start) {
        tail_start = tail_start.saturating_add(1);
    }

    let truncated_bytes = tail_start.saturating_sub(head_end);
    let has_tail = tail_start < s.len();
    let marker = if has_tail {
        format!("\n[truncated {truncated_bytes} bytes]{clause}\n")
    } else {
        format!("\n[truncated {truncated_bytes} bytes]{clause}")
    };
    let kept_bytes = head_end.saturating_add(s.len().saturating_sub(tail_start));
    let mut out = String::with_capacity(kept_bytes.saturating_add(marker.len()));
    if let Some(prefix) = s.get(..head_end) {
        out.push_str(prefix);
    }
    out.push_str(&marker);
    if let Some(suffix) = s.get(tail_start..) {
        out.push_str(suffix);
    }
    (out, true, truncated_bytes)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_in_memory_spill_disposition_and_middle_out_truncation() {
        let store = ObservationStore::in_memory();
        let conv_id = ConversationId::new("conv_mem_spill");
        let call_id = ToolCallId::new("call_mem_spill");
        let body = format!("HEAD_START\n{}\nTAIL_END", "m".repeat(8_192));
        let disp = record_with_spill_disposition(
            &store,
            Some(&conv_id),
            &call_id,
            &body,
            &Provenance::Local,
        );
        assert_eq!(
            disp,
            SpillDisposition::Spilled {
                reference: "call_mem_spill".to_owned()
            }
        );
        let (out, was_truncated, omitted) =
            truncate_tool_result_with_disposition(&body, 512, &disp);
        assert!(was_truncated);
        assert!(omitted > 7_500);
        assert!(out.starts_with("HEAD_START\n"));
        assert!(out.ends_with("TAIL_END"));
        assert!(out.contains("recall via read_observation(ref=\"call_mem_spill\")"));
    }

    #[test]
    fn test_plan_capability_set_allows_canonical_read_file_and_denies_mutations() {
        assert!(
            PlanCapabilitySet::READ_ONLY.allows_tool(TOOL_NAME_READ_FILE, Permission::ReadLocal)
        );
        assert!(
            PlanCapabilitySet::READ_ONLY.allows_tool(TOOL_NAME_FILE_READ, Permission::ReadLocal)
        );
        assert!(
            !PlanCapabilitySet::READ_ONLY
                .allows_tool(crate::names::TOOL_NAME_WRITE_FILE, Permission::WriteLocal)
        );
        assert!(
            !PlanCapabilitySet::READ_ONLY
                .allows_tool(crate::names::TOOL_NAME_SHELL, Permission::Dangerous)
        );
    }
}
