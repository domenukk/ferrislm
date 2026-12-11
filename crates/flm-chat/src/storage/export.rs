//! Canonical `.flm.jsonl` trajectory export/import and human-readable Markdown rendering (`L165.D.4`, `L165.D.6`).
//!
//! `.flm.jsonl` is the single re-importable trajectory format: line 1 is a header record,
//! every following line is one self-contained message node (parents before children).
//! Import is crash-tolerant: every complete, well-formed line of a cut-off or partially
//! corrupted file still loads, and everything that had to be dropped is reported.

use std::collections::{HashMap, HashSet, VecDeque};

use flm_agent::{BookmarkEntry, ContentPart, Role, tools::todo_tool::TodoItem};

use crate::{
    error::ChatError,
    tree::{ConversationTree, MessageNode},
    types::MessageId,
};

/// Format identifier written in the JSONL trajectory header line.
pub const TRAJECTORY_JSONL_FORMAT: &str = "flm.trajectory.jsonl";
/// Current JSONL trajectory schema version.
pub const TRAJECTORY_JSONL_VERSION: u32 = 1;
/// File extension for shareable trajectories.
pub const TRAJECTORY_JSONL_EXTENSION: &str = ".flm.jsonl";

const JSON_KEY_NODES: &str = "nodes";
const RECORD_TYPE_HEADER: &str = "header";
const RECORD_TYPE_NODE: &str = "node";
const INITIAL_EXPORT_BUF_BYTES: usize = 512;
const APPROX_BYTES_PER_NODE: usize = 256;
const ERR_JSONL_EMPTY: &str = "trajectory is empty";
const ERR_JSONL_NOT_UTF8: &str = "trajectory is not valid UTF-8";
const ERR_JSONL_BAD_HEADER: &str = "first line must be a flm.trajectory.jsonl header";
const ERR_JSONL_UNSUPPORTED_VERSION: &str = "unsupported flm.trajectory.jsonl version";
const ERR_JSONL_TREE_NOT_OBJECT: &str = "trajectory header 'tree' must be a JSON object";
const ERR_JSONL_MISSING_ROOT: &str =
    "trajectory root message is missing or corrupt; nothing can be recovered";

/// Agent working state shared alongside a trajectory.
#[derive(Debug, Clone, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct TrajectorySidecar {
    /// Task checklist at export time.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub todos: Vec<TodoItem>,
    /// Active plan artifact markdown at export time.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub plan_markdown: Option<String>,
    /// Bookmarks that should survive context compaction after import.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub bookmarks: Vec<BookmarkEntry>,
}

#[derive(serde::Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum TrajectoryRecord {
    Header {
        format: String,
        version: u32,
        /// Tree metadata with `nodes` stripped (nodes follow, one per line).
        tree: Box<serde_json::Value>,
        #[serde(default)]
        sidecar: Box<TrajectorySidecar>,
    },
    Node {
        node: Box<MessageNode>,
    },
}

struct SortedMapRef<'a, K, V>(&'a HashMap<K, V>);

impl<K, V> serde::Serialize for SortedMapRef<'_, K, V>
where
    K: serde::Serialize + AsRef<str>,
    V: serde::Serialize,
{
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeMap;

        let mut entries: Vec<(&K, &V)> = self.0.iter().collect();
        entries.sort_by(|(a, _), (b, _)| a.as_ref().cmp(b.as_ref()));
        let mut ser_map = serializer.serialize_map(Some(entries.len()))?;
        for (k, v) in entries {
            ser_map.serialize_entry(k, v)?;
        }
        ser_map.end()
    }
}

#[derive(serde::Serialize)]
struct ConversationTreeHeaderRef<'a> {
    conversation_id: &'a crate::types::ConversationId,
    root: &'a Option<MessageId>,
    cursor: &'a Option<MessageId>,
    branch_counter: u32,
    title: &'a str,
    created_at: u64,
    updated_at: u64,
    preset: &'a crate::types::PresetId,
    last_applied_event_id: &'a Option<crate::events::EventId>,
    stats: &'a crate::stats::AggregateStats,
    artifacts: &'a crate::artifact::ArtifactStore,
    #[serde(skip_serializing_if = "Option::is_none")]
    parent_conversation_id: &'a Option<crate::types::ConversationId>,
    #[serde(skip_serializing_if = "Option::is_none")]
    forked_from_conversation_id: &'a Option<crate::types::ConversationId>,
    named_branches: SortedMapRef<'a, String, (crate::types::BranchId, Option<MessageId>)>,
    #[serde(skip_serializing_if = "Option::is_none")]
    active_branch_override: &'a Option<crate::types::BranchId>,
    #[serde(skip_serializing_if = "Option::is_none")]
    shared_kv_prefix_tokens: &'a Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    fork_cow_metrics: &'a Option<crate::turn::tree::ForkCowMetrics>,
    #[serde(skip_serializing_if = "Option::is_none")]
    active_adapter: &'a Option<flm_config::AdapterIdentity>,
    ensemble_turns: SortedMapRef<'a, MessageId, crate::ensemble::EnsembleTurnGroup>,
    #[cfg(not(target_arch = "wasm32"))]
    #[serde(skip_serializing_if = "Option::is_none")]
    thinking_resolution: &'a Option<crate::turn_prompt::ThinkingResolution>,
    #[cfg(not(target_arch = "wasm32"))]
    #[serde(skip_serializing_if = "Option::is_none")]
    conversation_tool_set: &'a Option<crate::turn_prompt::tool_set::ConversationToolSet>,
}

impl<'a> ConversationTreeHeaderRef<'a> {
    const fn from_tree(tree: &'a ConversationTree) -> Self {
        Self {
            conversation_id: &tree.conversation_id,
            root: &tree.root,
            cursor: &tree.cursor,
            branch_counter: tree.branch_counter,
            title: tree.title.as_str(),
            created_at: tree.created_at,
            updated_at: tree.updated_at,
            preset: &tree.preset,
            last_applied_event_id: &tree.last_applied_event_id,
            stats: &tree.stats,
            artifacts: &tree.artifacts,
            parent_conversation_id: &tree.parent_conversation_id,
            forked_from_conversation_id: &tree.forked_from_conversation_id,
            named_branches: SortedMapRef(&tree.named_branches),
            active_branch_override: &tree.active_branch_override,
            shared_kv_prefix_tokens: &tree.shared_kv_prefix_tokens,
            fork_cow_metrics: &tree.fork_cow_metrics,
            active_adapter: &tree.active_adapter,
            ensemble_turns: SortedMapRef(&tree.ensemble_turns),
            #[cfg(not(target_arch = "wasm32"))]
            thinking_resolution: &tree.thinking_resolution,
            #[cfg(not(target_arch = "wasm32"))]
            conversation_tool_set: &tree.conversation_tool_set,
        }
    }
}

#[derive(serde::Serialize)]
struct TrajectoryRecordHeaderRef<'a> {
    #[serde(rename = "type")]
    record_type: &'static str,
    format: &'static str,
    version: u32,
    tree: ConversationTreeHeaderRef<'a>,
    sidecar: &'a TrajectorySidecar,
}

#[derive(serde::Serialize)]
struct TrajectoryRecordNodeRef<'a> {
    #[serde(rename = "type")]
    record_type: &'static str,
    node: &'a MessageNode,
}

/// Why a JSONL line was dropped during import.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SkippedLineKind {
    /// Final line without a trailing newline that does not parse (export was cut off).
    TruncatedTail,
    /// A complete line that is not a valid node record.
    Malformed,
    /// A second header record after line 1.
    UnexpectedHeader,
}

/// One dropped JSONL line.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SkippedLine {
    /// 1-based line number in the input.
    pub line: usize,
    /// Reason the line was dropped.
    pub kind: SkippedLineKind,
}

/// Whether the active cursor survived import unchanged.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum CursorRecovery {
    /// The exported cursor node was present.
    #[default]
    Intact,
    /// The exported cursor node was lost; the cursor now points at the most recent surviving node.
    Repaired,
}

/// Everything that had to be dropped or repaired while importing a trajectory.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct JsonlImportReport {
    /// Lines that could not be used.
    pub skipped_lines: Vec<SkippedLine>,
    /// Well-formed nodes dropped because an ancestor was lost.
    pub pruned_orphan_nodes: usize,
    /// Cursor recovery outcome.
    pub cursor: CursorRecovery,
}

impl JsonlImportReport {
    /// Returns `true` when the trajectory loaded without any loss or repair.
    #[must_use]
    pub fn is_lossless(&self) -> bool {
        self.skipped_lines.is_empty()
            && self.pruned_orphan_nodes == 0
            && self.cursor == CursorRecovery::Intact
    }
}

/// A trajectory loaded from `.flm.jsonl`.
#[derive(Debug, Clone)]
pub struct ImportedTrajectory {
    /// Reconstructed, invariant-checked conversation tree.
    pub tree: ConversationTree,
    /// Agent working state exported alongside the tree.
    pub sidecar: TrajectorySidecar,
    /// What (if anything) was lost or repaired.
    pub report: JsonlImportReport,
}

fn trajectory_err(details: impl Into<String>) -> ChatError {
    ChatError::Serialization {
        details: details.into(),
    }
}

/// Parent-before-child node ordering so streams can be replayed and truncated safely.
fn ordered_nodes(tree: &ConversationTree) -> Vec<&MessageNode> {
    let mut out = Vec::with_capacity(tree.nodes.len());
    let mut seen = HashSet::with_capacity(tree.nodes.len());
    let mut queue: VecDeque<MessageId> = tree.root.iter().cloned().collect();
    while let Some(id) = queue.pop_front() {
        let Some(node) = tree.nodes.get(&id) else {
            continue;
        };
        if !seen.insert(id) {
            continue;
        }
        out.push(node);
        queue.extend(node.children.iter().cloned());
    }
    let mut rest: Vec<&MessageNode> = tree
        .nodes
        .values()
        .filter(|n| !seen.contains(&n.id))
        .collect();
    rest.sort_by(|a, b| {
        a.created_at
            .cmp(&b.created_at)
            .then_with(|| a.id.as_str().cmp(b.id.as_str()))
    });
    out.extend(rest);
    out
}

/// Exports a conversation tree as `.flm.jsonl`: one header line, then one node per line.
///
/// Every branch, tool call ID, tool result (sync or async), reasoning trace and message meta is kept.
///
/// # Errors
/// Returns [`ChatError::Serialization`] if serialization fails.
pub fn export_to_jsonl(
    tree: &ConversationTree,
    sidecar: &TrajectorySidecar,
) -> Result<Vec<u8>, ChatError> {
    let nodes = ordered_nodes(tree);
    let mut out = Vec::with_capacity(
        INITIAL_EXPORT_BUF_BYTES.saturating_add(nodes.len().saturating_mul(APPROX_BYTES_PER_NODE)),
    );
    let header = TrajectoryRecordHeaderRef {
        record_type: RECORD_TYPE_HEADER,
        format: TRAJECTORY_JSONL_FORMAT,
        version: TRAJECTORY_JSONL_VERSION,
        tree: ConversationTreeHeaderRef::from_tree(tree),
        sidecar,
    };
    serde_json::to_writer(&mut out, &header)?;
    out.push(b'\n');
    for node in nodes {
        let record = TrajectoryRecordNodeRef {
            record_type: RECORD_TYPE_NODE,
            node,
        };
        serde_json::to_writer(&mut out, &record)?;
        out.push(b'\n');
    }
    Ok(out)
}

fn parse_header(line: &str) -> Result<(ConversationTree, TrajectorySidecar), ChatError> {
    let Ok(TrajectoryRecord::Header {
        format,
        version,
        mut tree,
        sidecar,
    }) = serde_json::from_str::<TrajectoryRecord>(line)
    else {
        return Err(trajectory_err(ERR_JSONL_BAD_HEADER));
    };
    if format != TRAJECTORY_JSONL_FORMAT {
        return Err(trajectory_err(ERR_JSONL_BAD_HEADER));
    }
    if version > TRAJECTORY_JSONL_VERSION {
        return Err(trajectory_err(format!(
            "{ERR_JSONL_UNSUPPORTED_VERSION}: {version}"
        )));
    }
    tree.as_object_mut()
        .ok_or_else(|| trajectory_err(ERR_JSONL_TREE_NOT_OBJECT))?
        .insert(
            JSON_KEY_NODES.to_owned(),
            serde_json::Value::Object(serde_json::Map::new()),
        );
    Ok((serde_json::from_value(*tree)?, *sidecar))
}

/// Keeps only nodes reachable from a parentless node via surviving parents, fixes `children`,
/// named-branch cursors and the active cursor. Returns `(pruned_orphans, cursor_recovery)`.
fn repair_tree(tree: &mut ConversationTree) -> Result<(usize, CursorRecovery), ChatError> {
    if let Some(root) = &tree.root
        && !tree.nodes.contains_key(root)
    {
        return Err(trajectory_err(ERR_JSONL_MISSING_ROOT));
    }

    let mut by_parent: HashMap<&MessageId, Vec<&MessageId>> = HashMap::new();
    let mut queue: VecDeque<&MessageId> = VecDeque::new();
    for node in tree.nodes.values() {
        match &node.parent {
            Some(parent) => by_parent.entry(parent).or_default().push(&node.id),
            None => queue.push_back(&node.id),
        }
    }
    let mut reachable: HashSet<MessageId> = HashSet::with_capacity(tree.nodes.len());
    while let Some(id) = queue.pop_front() {
        if reachable.insert(id.clone())
            && let Some(kids) = by_parent.get(id)
        {
            queue.extend(kids.iter().copied());
        }
    }

    let before = tree.nodes.len();
    tree.nodes.retain(|id, _| reachable.contains(id));
    let pruned = before - tree.nodes.len();
    for node in tree.nodes.values_mut() {
        node.children.retain(|c| reachable.contains(c));
    }
    for (_, cursor) in tree.named_branches.values_mut() {
        if cursor.as_ref().is_some_and(|c| !reachable.contains(c)) {
            *cursor = None;
        }
    }

    let cursor_lost = tree.cursor.as_ref().is_some_and(|c| !reachable.contains(c));
    let recovery = if cursor_lost {
        tree.cursor = tree
            .nodes
            .values()
            .max_by(|a, b| {
                a.created_at
                    .cmp(&b.created_at)
                    .then_with(|| a.id.as_str().cmp(b.id.as_str()))
            })
            .map(|n| n.id.clone());
        CursorRecovery::Repaired
    } else {
        CursorRecovery::Intact
    };
    Ok((pruned, recovery))
}

/// Imports a `.flm.jsonl` trajectory.
///
/// Tolerates a cut-off final line and corrupt node lines: they are skipped and reported, nodes
/// whose ancestors were lost are pruned, and a lost cursor is repaired. Only an unreadable header
/// or a missing root message is fatal.
///
/// # Errors
/// Returns [`ChatError`] for an empty/unreadable/unsupported header, a lost root, or violated
/// tree invariants after repair.
pub fn import_from_jsonl(bytes: &[u8]) -> Result<ImportedTrajectory, ChatError> {
    let text = std::str::from_utf8(bytes).map_err(|err| {
        tracing::debug!(error = %err, "invalid UTF-8 in JSONL trajectory import");
        trajectory_err(ERR_JSONL_NOT_UTF8)
    })?;
    let ends_with_newline = text.ends_with('\n');
    let mut lines = text
        .lines()
        .enumerate()
        .map(|(idx, line)| (idx + 1, line))
        .filter(|(_, line)| !line.trim().is_empty())
        .peekable();

    let (_, header_line) = lines
        .next()
        .ok_or_else(|| trajectory_err(ERR_JSONL_EMPTY))?;
    let (mut tree, sidecar) = parse_header(header_line)?;
    let mut report = JsonlImportReport::default();

    while let Some((line_no, line)) = lines.next() {
        let is_last = lines.peek().is_none();
        match serde_json::from_str::<TrajectoryRecord>(line) {
            Ok(TrajectoryRecord::Node { node }) => {
                tree.nodes.insert(node.id.clone(), *node);
            }
            Ok(TrajectoryRecord::Header { .. }) => report.skipped_lines.push(SkippedLine {
                line: line_no,
                kind: SkippedLineKind::UnexpectedHeader,
            }),
            Err(err) => {
                let kind = if is_last && !ends_with_newline {
                    SkippedLineKind::TruncatedTail
                } else {
                    SkippedLineKind::Malformed
                };
                tracing::warn!(line = line_no, ?kind, error = %err, "skipping unreadable trajectory line");
                report.skipped_lines.push(SkippedLine {
                    line: line_no,
                    kind,
                });
            }
        }
    }

    let (pruned, cursor) = repair_tree(&mut tree)?;
    report.pruned_orphan_nodes = pruned;
    report.cursor = cursor;
    tree.validate_invariants()?;
    Ok(ImportedTrajectory {
        tree,
        sidecar,
        report,
    })
}

/// Renders the linear message path along the active cursor as a formatted Markdown document.
///
/// Markdown is a read-only rendering for humans; it is not re-importable.
///
/// # Errors
/// Returns [`ChatError`] if traversing the cursor path encounters structural defects.
pub fn export_to_markdown(tree: &ConversationTree) -> Result<Vec<u8>, ChatError> {
    let mut out = String::new();
    out.push_str("# ");
    out.push_str(&tree.title);
    out.push_str("\n\n*Preset:* `");
    out.push_str(tree.preset.as_str());
    out.push_str("` | *Created:* ");
    out.push_str(&tree.created_at.to_string());
    out.push_str("\n\n---\n\n");

    let path = tree.path_to_cursor();
    for node in path {
        let role_str = match node.message.role {
            Role::System => "System",
            Role::User => "User",
            Role::Assistant => "Assistant",
            Role::Tool => "Tool Observation",
        };

        out.push_str("### ");
        out.push_str(role_str);
        out.push_str("\n\n");

        for part in &node.message.content {
            match part {
                ContentPart::Text(t) => {
                    out.push_str(t);
                    out.push_str("\n\n");
                }
                ContentPart::Reasoning(r) => {
                    out.push_str("> _Thinking:_\n");
                    for line in r.lines() {
                        out.push_str("> ");
                        out.push_str(line);
                        out.push('\n');
                    }
                    out.push_str("\n\n");
                }
                ContentPart::ToolCall {
                    name, arguments, ..
                } => {
                    out.push_str("```tool_call\n");
                    out.push_str(name);
                    out.push('(');
                    out.push_str(arguments);
                    out.push_str(")\n```\n\n");
                }
                ContentPart::ToolResult {
                    output, is_error, ..
                } => {
                    if *is_error {
                        out.push_str("**Tool Error:**\n```\n");
                    } else {
                        out.push_str("**Tool Result:**\n```\n");
                    }
                    out.push_str(output);
                    out.push_str("\n```\n\n");
                }
            }
        }

        out.push_str("---\n\n");
    }

    Ok(out.into_bytes())
}
