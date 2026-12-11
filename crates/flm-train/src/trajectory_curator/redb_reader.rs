//! Binary `trajectories.redb` B-tree page and `ConversationTree` snapshot reader for [`super::TrajectoryDatasetCurator`].

use std::{collections::BTreeMap, path::Path};

use flm_tokenizer::Tokenizer as _;
use serde::Deserialize;

use super::{
    ConversationTrajectory, DEFAULT_TRAJECTORY_REDB_FILENAME, EnsembleSplitBranchRecord,
    EnsembleSplitTurnGroup, TrajectoryTurnRecord, TrajectoryTurnRole,
};

/// Canonical 9-byte `redb` v4 file magic header (`"redb\x1a\x0a\r\n\x00"`).
pub const REDB_FILE_MAGIC: [u8; 9] = *b"redb\x1a\x0a\r\n\x00";

const REDB_PAGE_SIZE: usize = 4096;

/// Extract all balanced top-level UTF-8 JSON object slices (`{ ... }`) from a binary `redb` page stream.
#[must_use]
pub(super) fn extract_json_objects_from_binary_pages(raw: &[u8]) -> Vec<&[u8]> {
    let mut objects = Vec::new();
    let mut i = 0_usize;
    while i < raw.len() {
        if raw.get(i) != Some(&b'{') {
            i += 1;
            continue;
        }
        let start = i;
        let mut depth = 0_usize;
        let mut in_string = false;
        let mut escaped = false;
        let mut j = i;
        let mut valid = true;

        while j < raw.len() {
            let Some(&b) = raw.get(j) else {
                break;
            };
            if in_string {
                if escaped {
                    escaped = false;
                } else if b == b'\\' {
                    escaped = true;
                } else if b == b'"' {
                    in_string = false;
                } else if b < 0x20 && b != b'\n' && b != b'\r' && b != b'\t' {
                    valid = false;
                    break;
                }
            } else {
                match b {
                    b'"' => in_string = true,
                    b'{' => depth += 1,
                    b'}' => {
                        depth = depth.saturating_sub(1);
                        if depth == 0 {
                            if let Some(slice) = raw.get(start..=j) {
                                objects.push(slice);
                            }
                            i = j + 1;
                            break;
                        }
                    }
                    b if b < 0x20 && b != b'\n' && b != b'\r' && b != b'\t' => {
                        valid = false;
                        break;
                    }
                    _ => {}
                }
            }
            j += 1;
        }
        if !valid || depth != 0 {
            i = start + 1;
        }
    }
    objects
}

fn tokenize_turn_text(text: &str) -> Vec<u32> {
    let bpe = crate::student::default_bpe_tokenizer();
    match bpe.encode(text, false) {
        Ok(tokens) if !tokens.is_empty() => tokens,
        Ok(_) => text.bytes().map(u32::from).collect(),
        Err(err) => {
            tracing::debug!(error = %err, "BPE encode fallback in redb trajectory reader");
            text.bytes().map(u32::from).collect()
        }
    }
}

#[derive(Debug, Default, Clone, Copy, Deserialize)]
struct RawMetadataFlags {
    #[serde(default)]
    diff_accepted: Option<bool>,
    #[serde(default)]
    accepted: Option<bool>,
    #[serde(default)]
    starred: Option<bool>,
    #[serde(default)]
    user_starred: Option<bool>,
    #[serde(default)]
    bookmarked: Option<bool>,
}

impl RawMetadataFlags {
    const fn diff_accepted_flag(self) -> Option<bool> {
        match self.diff_accepted {
            Some(v) => Some(v),
            None => self.accepted,
        }
    }

    const fn starred_flag(self) -> Option<bool> {
        match self.starred {
            Some(v) => Some(v),
            None => match self.user_starred {
                Some(v) => Some(v),
                None => self.bookmarked,
            },
        }
    }
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum RawBookmarkEntry {
    NodeId(String),
    Other(serde::de::IgnoredAny),
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum RawBookmarks {
    Map(BTreeMap<String, RawBookmarkEntry>),
    List(Vec<RawBookmarkEntry>),
    Other(serde::de::IgnoredAny),
}

impl RawBookmarks {
    fn contains_node(&self, node_id: &str) -> bool {
        match self {
            Self::Map(map) => {
                map.contains_key(node_id)
                    || map
                        .values()
                        .any(|v| matches!(v, RawBookmarkEntry::NodeId(id) if id == node_id))
            }
            Self::List(items) => items
                .iter()
                .any(|v| matches!(v, RawBookmarkEntry::NodeId(id) if id == node_id)),
            Self::Other(_) => false,
        }
    }
}

#[derive(Debug, Default, Deserialize)]
struct RawToolPayload {
    #[serde(default)]
    id: Option<String>,
    #[serde(default)]
    name: Option<String>,
    #[serde(default)]
    output: Option<String>,
    #[serde(default)]
    content: Option<String>,
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum RawToolEnvelope {
    Payload(RawToolPayload),
    Text(String),
    Other(serde::de::IgnoredAny),
}

impl RawToolEnvelope {
    fn render_call(&self, fallback_name: Option<&str>) -> String {
        match self {
            Self::Payload(p) => {
                let name = p.name.as_deref().or(fallback_name).unwrap_or("tool");
                match p.id.as_deref() {
                    Some(id) => format!("<tool_call name=\"{name}\" id=\"{id}\"/>"),
                    None => format!("<tool_call name=\"{name}\"/>"),
                }
            }
            Self::Text(text) => text.clone(),
            Self::Other(_) => {
                let name = fallback_name.unwrap_or("tool");
                format!("<tool_call name=\"{name}\"/>")
            }
        }
    }

    fn render_result(&self, fallback_output: Option<&str>) -> String {
        if let Some(out) = fallback_output {
            return out.to_owned();
        }
        match self {
            Self::Payload(p) => p
                .output
                .as_deref()
                .or(p.content.as_deref())
                .unwrap_or("<tool_result/>")
                .to_owned(),
            Self::Text(text) => text.clone(),
            Self::Other(_) => "<tool_result/>".to_owned(),
        }
    }
}

#[derive(Debug, Default, Deserialize)]
struct RawContentObject {
    #[serde(rename = "Text", default)]
    text_upper: Option<String>,
    #[serde(default)]
    text: Option<String>,
    #[serde(rename = "type", default)]
    kind: Option<String>,
    #[serde(default)]
    name: Option<String>,
    #[serde(default)]
    output: Option<String>,
    #[serde(rename = "ToolCall", default)]
    tool_call: Option<RawToolEnvelope>,
    #[serde(rename = "ToolResult", default)]
    tool_result: Option<RawToolEnvelope>,
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum RawContentPart {
    Plain(String),
    Object(Box<RawContentObject>),
    Other(serde::de::IgnoredAny),
}

#[derive(Debug, Default, Deserialize)]
#[serde(untagged)]
enum RawMessageContent {
    Parts(Vec<RawContentPart>),
    Text(String),
    #[default]
    Missing,
    Other(serde::de::IgnoredAny),
}

impl RawMessageContent {
    fn extract_text_and_tool_flags(&self) -> (String, bool, bool) {
        match self {
            Self::Parts(parts) => {
                let mut text_parts = Vec::new();
                let mut is_tool_call = false;
                let mut is_tool_result = false;
                for part in parts {
                    match part {
                        RawContentPart::Plain(s) => text_parts.push(s.clone()),
                        RawContentPart::Object(obj) => {
                            if let Some(t) = obj.text_upper.as_deref().or(obj.text.as_deref()) {
                                text_parts.push(t.to_owned());
                            } else if let Some(tc) = &obj.tool_call {
                                is_tool_call = true;
                                text_parts.push(tc.render_call(obj.name.as_deref()));
                            } else if obj.kind.as_deref() == Some("tool_call") {
                                is_tool_call = true;
                                let name = obj.name.as_deref().unwrap_or("tool");
                                text_parts.push(format!("<tool_call name=\"{name}\"/>"));
                            } else if let Some(tr) = &obj.tool_result {
                                is_tool_result = true;
                                text_parts.push(tr.render_result(obj.output.as_deref()));
                            } else if obj.kind.as_deref() == Some("tool_result") {
                                is_tool_result = true;
                                text_parts.push(
                                    obj.output.as_deref().unwrap_or("<tool_result/>").to_owned(),
                                );
                            }
                        }
                        RawContentPart::Other(_) => {}
                    }
                }
                (text_parts.join("\n"), is_tool_call, is_tool_result)
            }
            Self::Text(s) => (s.clone(), false, false),
            Self::Missing | Self::Other(_) => (String::new(), false, false),
        }
    }
}

#[derive(Debug, Default, Deserialize)]
struct RawNodeMessage {
    #[serde(default)]
    role: Option<String>,
    #[serde(default)]
    content: RawMessageContent,
    #[serde(default)]
    diff_accepted: Option<bool>,
    #[serde(default)]
    accepted: Option<bool>,
    #[serde(default)]
    starred: Option<bool>,
    #[serde(default)]
    user_starred: Option<bool>,
    #[serde(default)]
    bookmarked: Option<bool>,
    #[serde(default)]
    metadata: Option<RawMetadataFlags>,
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum RawChildRef {
    Id(String),
    Other(serde::de::IgnoredAny),
}

#[derive(Debug, Default, Deserialize)]
struct RawConversationNode {
    #[serde(default)]
    created_at: Option<u64>,
    #[serde(default)]
    execution_status: Option<String>,
    #[serde(default)]
    message: Option<RawNodeMessage>,
    #[serde(default)]
    children: Vec<RawChildRef>,
    #[serde(default)]
    diff_accepted: Option<bool>,
    #[serde(default)]
    accepted: Option<bool>,
    #[serde(default)]
    starred: Option<bool>,
    #[serde(default)]
    user_starred: Option<bool>,
    #[serde(default)]
    bookmarked: Option<bool>,
    #[serde(default)]
    metadata: Option<RawMetadataFlags>,
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum RawNodeEntry {
    Node(Box<RawConversationNode>),
    Other(serde::de::IgnoredAny),
}

#[derive(Debug, Deserialize)]
struct RawConversationTreeSnapshot {
    conversation_id: String,
    nodes: BTreeMap<String, RawNodeEntry>,
    #[serde(default)]
    bookmarks: Option<RawBookmarks>,
}

fn resolve_diff_accepted(node: &RawConversationNode, msg: &RawNodeMessage) -> bool {
    node.diff_accepted
        .or_else(|| node.metadata.and_then(|m| m.diff_accepted))
        .or(msg.diff_accepted)
        .or_else(|| msg.metadata.and_then(|m| m.diff_accepted))
        .or(node.accepted)
        .or_else(|| node.metadata.and_then(RawMetadataFlags::diff_accepted_flag))
        .or(msg.accepted)
        .or_else(|| msg.metadata.and_then(RawMetadataFlags::diff_accepted_flag))
        .unwrap_or(false)
}

fn resolve_starred(node: &RawConversationNode, msg: &RawNodeMessage) -> bool {
    node.starred
        .or_else(|| node.metadata.and_then(|m| m.starred))
        .or(msg.starred)
        .or_else(|| msg.metadata.and_then(|m| m.starred))
        .or(node.user_starred)
        .or_else(|| node.metadata.and_then(|m| m.user_starred))
        .or(msg.user_starred)
        .or_else(|| msg.metadata.and_then(|m| m.user_starred))
        .or(node.bookmarked)
        .or_else(|| node.metadata.and_then(RawMetadataFlags::starred_flag))
        .or(msg.bookmarked)
        .or_else(|| msg.metadata.and_then(RawMetadataFlags::starred_flag))
        .unwrap_or(false)
}

fn parse_conversation_tree_snapshot_json(slice: &[u8]) -> Option<ConversationTrajectory> {
    let snapshot: RawConversationTreeSnapshot = match serde_json::from_slice(slice) {
        Ok(parsed) => parsed,
        Err(err) => {
            tracing::trace!(error = %err, "candidate slice in redb page is not a ConversationTree snapshot");
            return None;
        }
    };
    if snapshot.conversation_id.is_empty() || snapshot.nodes.is_empty() {
        return None;
    }

    let mut ordered_nodes: Vec<(u64, &str, &RawConversationNode)> = Vec::new();
    for (node_id, entry) in &snapshot.nodes {
        let RawNodeEntry::Node(node) = entry else {
            continue;
        };
        let created_at = match node.created_at.as_ref() {
            Some(&val) => val,
            None => 0,
        };
        ordered_nodes.push((created_at, node_id.as_str(), node.as_ref()));
    }
    ordered_nodes.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(b.1)));

    let mut turns = Vec::with_capacity(ordered_nodes.len());
    let mut ensemble_groups = Vec::new();

    for &(_ts, node_id, node) in &ordered_nodes {
        let Some(msg) = &node.message else {
            continue;
        };
        let role_str = msg.role.as_deref().unwrap_or("user").to_ascii_lowercase();
        let (content, is_tool_call, is_tool_result) = msg.content.extract_text_and_tool_flags();
        if content.trim().is_empty() {
            continue;
        }
        let role = if is_tool_result || role_str == "tool" {
            TrajectoryTurnRole::ToolStdout
        } else if is_tool_call || content.contains("<tool_call") {
            TrajectoryTurnRole::ToolCall
        } else if role_str == "system" {
            TrajectoryTurnRole::System
        } else if role_str == "assistant" {
            TrajectoryTurnRole::Assistant
        } else {
            TrajectoryTurnRole::User
        };

        let failed = node
            .execution_status
            .as_deref()
            .unwrap_or("completed")
            .to_ascii_lowercase()
            .contains("fail");
        let token_ids = tokenize_turn_text(&content);
        if token_ids.is_empty() {
            continue;
        }

        let is_bookmarked_node = snapshot
            .bookmarks
            .as_ref()
            .is_some_and(|bm| bm.contains_node(node_id));
        let diff_accepted = !failed && resolve_diff_accepted(node, msg);
        let user_starred = !failed && (is_bookmarked_node || resolve_starred(node, msg));

        turns.push(TrajectoryTurnRecord {
            turn_id: node_id.to_owned(),
            role,
            content,
            token_ids,
            tool_exit_code: if failed { Some(1) } else { Some(0) },
            verification_passed: !failed,
            diff_accepted,
            user_starred,
        });

        if node.children.len() >= 2
            && let Some(group) =
                build_ensemble_group_for_node(node_id, node, &snapshot.nodes, &turns)
        {
            ensemble_groups.push(group);
        }
    }

    if turns.is_empty() && ensemble_groups.is_empty() {
        return None;
    }
    Some(ConversationTrajectory {
        conversation_id: snapshot.conversation_id,
        turns,
        ensemble_groups,
    })
}

fn build_ensemble_group_for_node(
    node_id: &str,
    node: &RawConversationNode,
    nodes: &BTreeMap<String, RawNodeEntry>,
    turns: &[TrajectoryTurnRecord],
) -> Option<EnsembleSplitTurnGroup> {
    let prompt_tokens = turns
        .last()
        .map_or_else(|| vec![2, 4, 6, 8], |t| t.token_ids.clone());
    let prompt_text = turns.last().map_or_else(String::new, |t| t.content.clone());
    let child_count = node.children.len();
    let mut branches = Vec::new();
    for (b_idx, child_ref) in node.children.iter().enumerate() {
        let RawChildRef::Id(child_id) = child_ref else {
            continue;
        };
        let Some(RawNodeEntry::Node(child_node)) = nodes.get(child_id) else {
            continue;
        };
        let Some(child_msg) = &child_node.message else {
            continue;
        };
        let (child_text, _is_call, _is_result) = child_msg.content.extract_text_and_tool_flags();
        let child_tokens = tokenize_turn_text(&child_text);
        if child_tokens.is_empty() {
            continue;
        }
        let is_winner = b_idx + 1 == child_count;
        branches.push(EnsembleSplitBranchRecord {
            branch_index: b_idx,
            role_label: format!("Branch_{b_idx}"),
            completion_text: child_text,
            completion_tokens: child_tokens,
            selected_as_winner: is_winner,
            tool_exit_code: Some(i32::from(!is_winner)),
        });
    }
    if branches.len() >= 2 {
        Some(EnsembleSplitTurnGroup {
            group_id: format!("tree_split_{node_id}"),
            prompt_text,
            prompt_tokens,
            branches,
            is_user_regeneration: true,
        })
    } else {
        None
    }
}

/// Parse [`ConversationTrajectory`] records from a binary `trajectories.redb` database byte stream.
///
/// Inspects `redb` B-tree leaf pages for both direct [`ConversationTrajectory`] table records and
/// `flm-chat` `ConversationTree` snapshots stored in `TABLE_SNAPSHOTS`.
///
/// # Errors
/// Returns an error string if `raw` does not begin with [`REDB_FILE_MAGIC`] or contains zero valid trajectory records.
pub(super) fn parse_trajectories_from_redb_bytes(
    raw: &[u8],
) -> Result<Vec<ConversationTrajectory>, String> {
    if !raw.starts_with(&REDB_FILE_MAGIC) {
        return Err("file does not start with valid 9-byte redb magic header".to_owned());
    }
    let body = raw.get(REDB_FILE_MAGIC.len()..).unwrap_or(&[]);
    let candidate_slices = extract_json_objects_from_binary_pages(body);
    let mut by_id: BTreeMap<String, ConversationTrajectory> = BTreeMap::new();

    for slice in candidate_slices {
        match serde_json::from_slice::<ConversationTrajectory>(slice) {
            Ok(traj)
                if !traj.conversation_id.is_empty()
                    && (!traj.turns.is_empty() || !traj.ensemble_groups.is_empty()) =>
            {
                let replace = by_id.get(&traj.conversation_id).is_none_or(|prev| {
                    (traj.turns.len(), traj.ensemble_groups.len())
                        >= (prev.turns.len(), prev.ensemble_groups.len())
                });
                if replace {
                    by_id.insert(traj.conversation_id.clone(), traj);
                }
                continue;
            }
            Ok(_) => {}
            Err(err) => {
                tracing::trace!(error = %err, "candidate slice in redb page is not a ConversationTrajectory");
            }
        }
        if let Some(tree_traj) = parse_conversation_tree_snapshot_json(slice) {
            let replace = by_id.get(&tree_traj.conversation_id).is_none_or(|prev| {
                (tree_traj.turns.len(), tree_traj.ensemble_groups.len())
                    >= (prev.turns.len(), prev.ensemble_groups.len())
            });
            if replace {
                by_id.insert(tree_traj.conversation_id.clone(), tree_traj);
            }
        }
    }

    if by_id.is_empty() {
        return Err(
            "trajectories.redb contains zero conversation trajectory or snapshot records"
                .to_owned(),
        );
    }
    Ok(by_id.into_values().collect())
}

/// Serialize [`ConversationTrajectory`] records into a page-aligned binary `trajectories.redb` image.
///
/// # Errors
/// Returns an error string if JSON serialization fails.
pub(super) fn encode_trajectories_to_redb_bytes(
    trajectories: &[ConversationTrajectory],
) -> Result<Vec<u8>, String> {
    let mut buf = Vec::with_capacity(REDB_PAGE_SIZE * 2);
    buf.extend_from_slice(&REDB_FILE_MAGIC);
    buf.extend_from_slice(&4096_u32.to_le_bytes());
    buf.resize(REDB_PAGE_SIZE, 0_u8);

    for traj in trajectories {
        let key_bytes = traj.conversation_id.as_bytes();
        let val_bytes = serde_json::to_vec(traj)
            .map_err(|e| format!("serialize ConversationTrajectory for redb page: {e}"))?;
        let key_len = u32::try_from(key_bytes.len())
            .map_err(|e| format!("conversation_id byte length exceeds u32: {e}"))?;
        let val_len = u32::try_from(val_bytes.len())
            .map_err(|e| format!("trajectory JSON byte length exceeds u32: {e}"))?;
        buf.extend_from_slice(&key_len.to_le_bytes());
        buf.extend_from_slice(&val_len.to_le_bytes());
        buf.extend_from_slice(key_bytes);
        buf.extend_from_slice(&val_bytes);
        buf.push(b'\n');
    }
    let rem = buf.len() % REDB_PAGE_SIZE;
    if rem != 0 {
        buf.resize(buf.len() + (REDB_PAGE_SIZE - rem), 0_u8);
    }
    Ok(buf)
}

/// Resolve and load [`ConversationTrajectory`] records from `store_path` (supporting binary `trajectories.redb`,
/// JSON arrays, JSONL streams, or directories containing `trajectories.redb`).
///
/// Returns `Ok(None)` if `store_path` does not exist yet so the caller can fall back to defaults.
///
/// # Errors
/// Returns an error string if an existing file at `store_path` is malformed or corrupted.
pub(super) fn try_load_trajectories_from_path(
    store_path: &Path,
) -> Result<Option<Vec<ConversationTrajectory>>, String> {
    let resolved = if store_path.is_dir() {
        let candidates = [
            store_path.join(DEFAULT_TRAJECTORY_REDB_FILENAME),
            store_path.join("trajectories.json"),
            store_path.join("trajectories.jsonl"),
        ];
        match candidates.into_iter().find(|p| p.is_file()) {
            Some(found) => found,
            None => return Ok(None),
        }
    } else if store_path.is_file() {
        store_path.to_path_buf()
    } else {
        return Ok(None);
    };

    let raw_bytes =
        std::fs::read(&resolved).map_err(|e| format!("read '{}': {e}", resolved.display()))?;
    if raw_bytes.is_empty() {
        return Ok(None);
    }
    if raw_bytes.starts_with(&REDB_FILE_MAGIC) {
        let parsed = parse_trajectories_from_redb_bytes(&raw_bytes)?;
        return Ok(Some(parsed));
    }

    let raw_str = std::str::from_utf8(&raw_bytes).map_err(|e| {
        format!(
            "trajectory store '{}' is neither a valid redb binary nor UTF-8 JSON: {e}",
            resolved.display()
        )
    })?;
    let trimmed = raw_str.trim();
    if trimmed.is_empty() {
        return Ok(None);
    }
    if trimmed.starts_with('[') {
        let parsed: Vec<ConversationTrajectory> = serde_json::from_str(trimmed)
            .map_err(|e| format!("parse trajectories JSON array: {e}"))?;
        if parsed.is_empty() {
            return Ok(None);
        }
        return Ok(Some(parsed));
    }
    if trimmed.starts_with('{') {
        let mut parsed = Vec::new();
        for line in trimmed.lines().filter(|l| !l.trim().is_empty()) {
            match serde_json::from_str::<ConversationTrajectory>(line) {
                Ok(conv) => {
                    parsed.push(conv);
                }
                Err(traj_err) => {
                    if let Some(tree_conv) = parse_conversation_tree_snapshot_json(line.as_bytes())
                    {
                        parsed.push(tree_conv);
                    } else {
                        return Err(format!(
                            "parse trajectory JSONL line in '{}': invalid ConversationTrajectory ({traj_err}) or ConversationTree record",
                            resolved.display()
                        ));
                    }
                }
            }
        }
        if !parsed.is_empty() {
            return Ok(Some(parsed));
        }
    }
    Err(format!(
        "unrecognized trajectory store format in '{}'",
        resolved.display()
    ))
}
