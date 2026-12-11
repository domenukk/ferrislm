#![forbid(unsafe_code)]
//! The `read_observation` tool: pages or searches the full bytes of an observation the model only
//! ever saw truncated or elided.

use serde::{Deserialize, Serialize};

use crate::{
    names::{
        OBSERVATION_DEFAULT_WINDOW_BYTES, OBSERVATION_START_OFFSET_BYTES,
        OBSERVATION_UNKNOWN_PROVENANCE_URL, TOOL_NAME_READ_OBSERVATION,
    },
    observation::{
        ObservationError, ObservationRef, ObservationStore, RecalledSearch, RecalledWindow,
        search_observation, window_observation,
    },
    permission::Permission,
    provenance::Provenance,
    tool::{Tool, ToolError, ToolSpec},
};

/// Strongly typed arguments of `read_observation`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct ReadObservationArgs {
    /// Handle of the observation to recall, as named by the truncation or elision marker.
    #[serde(rename = "ref")]
    #[schemars(rename = "ref")]
    pub reference: String,
    /// Byte offset the returned window starts at. Defaults to the start of the observation.
    #[serde(default)]
    pub offset: Option<usize>,
    /// Number of bytes to return, capped by the recall window policy.
    #[serde(default)]
    pub length: Option<usize>,
    /// Regular expression searched for instead of paging a window.
    #[serde(default)]
    pub pattern: Option<String>,
}

/// The recalled payload: either one page or the windows matching a pattern.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "mode", rename_all = "snake_case")]
pub enum ReadObservationPayload {
    /// A paged byte window of the observation.
    Window {
        /// The recalled window.
        #[serde(flatten)]
        window: RecalledWindow,
    },
    /// The windows matching a regular expression.
    Search {
        /// The matches found.
        #[serde(flatten)]
        search: RecalledSearch,
    },
}

/// Result of a `read_observation` call.
///
/// `provenance` is the provenance **stored with the original bytes**, not the permission class of
/// this tool: recalling network bytes returns [`Provenance::Network`], which re-arms
/// [`crate::provenance::TurnTaint`] and re-quarantines the payload.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReadObservationResult {
    /// Handle that was recalled.
    #[serde(rename = "ref")]
    pub reference: String,
    /// Provenance recorded with the original bytes, replayed verbatim.
    pub provenance: Provenance,
    /// Lowercase hex SHA-256 of the full observation, verified before this value was produced.
    pub sha256: String,
    /// The recalled payload.
    pub payload: ReadObservationPayload,
}

/// Recalls the full bytes of a truncated or compaction-elided tool observation.
///
/// # Permission
///
/// [`Permission::ReadLocal`], deliberately not [`Permission::Pure`]. A pure tool is a function of
/// its arguments alone; this one reads application-owned session state — the observation store,
/// whose bodies may live in the application's local data directory — and its result therefore
/// depends on what the session has recorded and on the filesystem. Classifying it as `Pure` would
/// also place it below `ReadLocal` in the risk ordering and let it slip past policies that gate
/// local reads.
#[derive(Debug, Clone)]
pub struct ReadObservationTool {
    spec: ToolSpec,
    store: ObservationStore,
}

impl ReadObservationTool {
    /// Creates a tool recalling from `store`, scoped to that handle's conversation.
    #[must_use]
    pub fn new(store: ObservationStore) -> Self {
        let spec = ToolSpec::for_rust_tool::<Self>(
            crate::prompts::render_tool_read_observation_description(),
        );
        Self { spec, store }
    }

    /// Returns the store this tool recalls from.
    #[must_use]
    pub const fn store(&self) -> &ObservationStore {
        &self.store
    }

    fn recall(
        &self,
        args: &ReadObservationArgs,
    ) -> Result<ReadObservationResult, ObservationError> {
        let reference = ObservationRef::parse(&args.reference)?;
        if args.pattern.is_some() && (args.offset.is_some() || args.length.is_some()) {
            return Err(ObservationError::InvalidRequest {
                reference: reference.to_string(),
                reason: "pass either 'offset'/'length' or 'pattern', never both".to_owned(),
            });
        }

        let stored = self.store.load_in_scope(&reference)?;
        let payload = match args.pattern.as_deref() {
            Some(pattern) => ReadObservationPayload::Search {
                search: search_observation(&stored, pattern)?,
            },
            None => ReadObservationPayload::Window {
                window: window_observation(
                    &stored,
                    args.offset.unwrap_or(OBSERVATION_START_OFFSET_BYTES),
                    args.length.unwrap_or(OBSERVATION_DEFAULT_WINDOW_BYTES),
                )?,
            },
        };

        Ok(ReadObservationResult {
            reference: reference.to_string(),
            provenance: stored.provenance,
            sha256: stored.sha256_hex,
            payload,
        })
    }
}

crate::impl_rust_tool_for!(
    ReadObservationTool,
    ReadObservationArgs,
    TOOL_NAME_READ_OBSERVATION,
    "Page or regex-search the full bytes of a truncated or elided observation.",
    crate::prompts::render_tool_read_observation_description
);

impl Tool for ReadObservationTool {
    fn spec(&self) -> &ToolSpec {
        &self.spec
    }

    fn permission(&self) -> Permission {
        Permission::ReadLocal
    }

    fn replayed_provenance(&self, output: &serde_json::Value) -> Option<Provenance> {
        let Some(field) = output.get(crate::names::FIELD_PROVENANCE) else {
            tracing::error!(
                "read_observation output carries no provenance field; failing closed as untrusted"
            );
            return Some(unknown_recall_provenance());
        };
        match Provenance::deserialize(field) {
            Ok(provenance) => Some(provenance),
            Err(err) => {
                tracing::error!(
                    error = %err,
                    "read_observation provenance field is malformed; failing closed as untrusted"
                );
                Some(unknown_recall_provenance())
            }
        }
    }

    fn execute_sync(&self, args: &serde_json::Value) -> Result<serde_json::Value, ToolError> {
        self.spec.validate_args(args)?;
        let parsed =
            ReadObservationArgs::deserialize(args).map_err(|err| ToolError::InvalidArgs {
                name: self.name().clone(),
                reason: format!("missing or malformed 'ref' argument: {err}"),
            })?;
        let result = self
            .recall(&parsed)
            .map_err(|err| err.into_tool_error(self.name().clone()))?;
        serde_json::to_value(result).map_err(|err| ToolError::ExecutionFailed {
            name: self.name().clone(),
            message: format!("failed serializing read_observation result: {err}"),
        })
    }
}

/// Provenance substituted when a recall result cannot report the provenance it stored.
///
/// It fails closed: an unreadable provenance is treated as untrusted network content so the
/// payload is still quarantined and still taints the turn.
fn unknown_recall_provenance() -> Provenance {
    Provenance::Network {
        url: OBSERVATION_UNKNOWN_PROVENANCE_URL.to_owned(),
    }
}
