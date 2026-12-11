#![forbid(unsafe_code)]
//! Self-contained cross-instance & cross-surface handoff capsule (`flm-handoff://v1/<base64url>`)
//! and CRDT DAG `MergeKeepNewer` reconciliation (`Track L95.F.2`, `Track L95.G.1`).

use std::{collections::HashMap, io::Read as _};

use base64::{Engine as _, engine::general_purpose::URL_SAFE_NO_PAD};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::{
    error::ChatError,
    maintenance::{compress_flmz, decompress_flmz_if_present, is_flmz_compressed},
    overview::{ConversationLiveState, UnreadBadgeKind},
    redb_decisions::PendingDecisionRecord,
    studio_features::{BookmarkEntry, SubagentStateSnapshot},
    tree::ConversationTree,
    types::{ConversationSummary, MessageId},
};

/// Canonical URI prefix for v1 conversation handoff capsules (`L95.F.2`).
pub const HANDOFF_URI_PREFIX: &str = "flm-handoff://v1/";

/// Current handoff capsule schema version (`1`).
pub const HANDOFF_CAPSULE_VERSION: u32 = 1;

/// Maximum decompressed handoff capsule payload size (`64 MiB`).
pub const MAX_HANDOFF_DECOMPRESSED_BYTES: usize = 64 * 1024 * 1024;

/// Length in bytes of the trailing SHA-256 integrity tag inside the base64url payload.
const SHA256_DIGEST_LEN: usize = 32;

/// Self-contained portable snapshot of a conversation (`Flutter <-> CLI` copy-paste handoff, `L95.F.2`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ConversationHandoffCapsule {
    /// Capsule schema version (`HANDOFF_CAPSULE_VERSION`).
    pub version: u32,
    /// UTC timestamp in milliseconds when the capsule was exported.
    pub exported_at_ms: u64,
    /// Conversation overview summary (including `live_state`, `unread_badge`, `is_pinned`, etc.).
    pub summary: ConversationSummary,
    /// Full conversation DAG (`nodes`, `root`, `cursor`).
    pub tree: ConversationTree,
    /// Unresolved human-in-the-loop decision records (`ask_question`, `ToolApproval`, etc.).
    #[serde(default)]
    pub pending_decisions: Vec<PendingDecisionRecord>,
    /// Optional subagent state snapshots associated with this conversation.
    #[serde(default)]
    pub subagent_snapshots: Vec<SubagentStateSnapshot>,
    /// Optional bookmarks associated with this conversation.
    #[serde(default)]
    pub bookmarks: Vec<BookmarkEntry>,
}

impl ConversationHandoffCapsule {
    /// Encodes this capsule into a `flm-handoff://v1/<base64url>` URI with `FLMZ` compression and
    /// a trailing 32-byte SHA-256 integrity digest (`L95.F.2`).
    ///
    /// # Errors
    /// Returns [`ChatError`] if serialization fails.
    pub fn to_handoff_uri(&self) -> Result<String, ChatError> {
        let mut normalized = self.clone();
        normalize_capsule(&mut normalized);
        let json_bytes = serde_json::to_vec(&normalized)?;
        let flmz_bytes = compress_flmz(&json_bytes);
        let digest = Sha256::digest(&flmz_bytes);
        let mut envelope = Vec::with_capacity(flmz_bytes.len() + SHA256_DIGEST_LEN);
        envelope.extend_from_slice(&flmz_bytes);
        envelope.extend_from_slice(digest.as_slice());
        let encoded = URL_SAFE_NO_PAD.encode(&envelope);
        Ok(format!("{HANDOFF_URI_PREFIX}{encoded}"))
    }

    /// Parses, verifies the SHA-256 integrity tag, decompresses (`<= 64 MiB` bound), and decodes
    /// a `flm-handoff://v1/<base64url>` URI (`L95.F.2`).
    ///
    /// # Errors
    /// Returns [`ChatError::InvalidArgument`] if the prefix, base64url encoding, SHA-256 checksum,
    /// `FLMZ` stream, or schema version is invalid.
    pub fn from_handoff_uri(uri: &str) -> Result<Self, ChatError> {
        let trimmed = uri.trim();
        let payload_b64 =
            trimmed
                .strip_prefix(HANDOFF_URI_PREFIX)
                .ok_or_else(|| ChatError::InvalidArgument {
                    reason: format!("handoff URI must start with `{HANDOFF_URI_PREFIX}`"),
                })?;
        if payload_b64.is_empty() {
            return Err(ChatError::InvalidArgument {
                reason: "handoff URI payload is empty".to_owned(),
            });
        }
        let envelope =
            URL_SAFE_NO_PAD
                .decode(payload_b64)
                .map_err(|err| ChatError::InvalidArgument {
                    reason: format!("invalid base64url in handoff URI: {err}"),
                })?;
        if envelope.len() <= SHA256_DIGEST_LEN + 4 {
            return Err(ChatError::InvalidArgument {
                reason:
                    "handoff URI envelope is truncated (smaller than FLMZ header + SHA-256 digest)"
                        .to_owned(),
            });
        }
        let split_at = envelope.len() - SHA256_DIGEST_LEN;
        let (flmz_bytes, expected_digest) = envelope.split_at(split_at);
        let actual_digest = Sha256::digest(flmz_bytes);
        if actual_digest.as_slice() != expected_digest {
            return Err(ChatError::InvalidArgument {
                reason:
                    "handoff URI SHA-256 integrity check failed (payload tampered or corrupted)"
                        .to_owned(),
            });
        }
        if !is_flmz_compressed(flmz_bytes) && !flmz_bytes.starts_with(b"{") {
            return Err(ChatError::InvalidArgument {
                reason: "handoff URI payload is missing valid compression or JSON header"
                    .to_owned(),
            });
        }
        if !is_flmz_compressed(flmz_bytes) && flmz_bytes.len() > MAX_HANDOFF_DECOMPRESSED_BYTES {
            return Err(ChatError::InvalidArgument {
                reason: format!(
                    "handoff URI decompressed payload exceeds {MAX_HANDOFF_DECOMPRESSED_BYTES} bytes"
                ),
            });
        }
        let json_bytes = decompress_flmz_if_present(flmz_bytes)?;
        if json_bytes.len() > MAX_HANDOFF_DECOMPRESSED_BYTES {
            return Err(ChatError::InvalidArgument {
                reason: format!(
                    "handoff URI decompressed payload exceeds {MAX_HANDOFF_DECOMPRESSED_BYTES} bytes"
                ),
            });
        }
        let mut capsule: Self =
            serde_json::from_slice(&json_bytes).map_err(|err| ChatError::InvalidArgument {
                reason: format!("invalid handoff capsule JSON: {err}"),
            })?;
        if capsule.version != HANDOFF_CAPSULE_VERSION {
            return Err(ChatError::InvalidArgument {
                reason: format!(
                    "unsupported handoff capsule version {} (expected {})",
                    capsule.version, HANDOFF_CAPSULE_VERSION
                ),
            });
        }
        if capsule.summary.id != capsule.tree.conversation_id {
            return Err(ChatError::InvalidArgument {
                reason: format!(
                    "handoff capsule conversation ID mismatch: summary `{}` vs tree `{}`",
                    capsule.summary.id.as_str(),
                    capsule.tree.conversation_id.as_str()
                ),
            });
        }
        normalize_capsule(&mut capsule);
        Ok(capsule)
    }

    /// Salvages a [`ConversationHandoffCapsule`] from a truncated or checksum-corrupted
    /// `flm-handoff://v1/<base64url>` URI copied across clipboards or terminals.
    ///
    /// # Errors
    /// Returns [`ChatError::InvalidArgument`] only if no conversation nodes or capsule fields
    /// could be recovered from the payload.
    pub fn salvage_from_handoff_uri(uri: &str) -> Result<Self, ChatError> {
        match Self::from_handoff_uri(uri) {
            Ok(clean) => return Ok(clean),
            Err(err) => {
                tracing::warn!(error = %err, "strict from_handoff_uri failed; attempting salvage_from_handoff_uri");
            }
        }
        let trimmed = uri.trim();
        let payload_b64 = trimmed.strip_prefix(HANDOFF_URI_PREFIX).unwrap_or(trimmed);
        // Decode the longest valid base64url prefix (aligned to 4-char blocks if truncated).
        let clean_b64: String = payload_b64
            .chars()
            .filter(|c| c.is_ascii_alphanumeric() || *c == '-' || *c == '_')
            .collect();
        let mut decoded = Vec::new();
        for trim_tail in 0..4 {
            if clean_b64.len() <= trim_tail {
                break;
            }
            let sub = &clean_b64[..clean_b64.len() - trim_tail];
            match URL_SAFE_NO_PAD.decode(sub) {
                Ok(bytes) => {
                    decoded = bytes;
                    break;
                }
                Err(err) => {
                    tracing::trace!(trim_tail, error = %err, "base64url prefix candidate required further tail trimming");
                }
            }
        }
        if decoded.is_empty() {
            return Err(ChatError::InvalidArgument {
                reason: "unable to decode base64url prefix from corrupted handoff URI".to_owned(),
            });
        }
        let flmz_slice = if decoded.len() > SHA256_DIGEST_LEN + 8 {
            decoded
                .get(..decoded.len() - SHA256_DIGEST_LEN)
                .unwrap_or(decoded.as_slice())
        } else {
            decoded.as_slice()
        };
        let mut decompressed = Vec::new();
        if flmz_slice.len() > 8 && is_flmz_compressed(flmz_slice) {
            match decompress_flmz_if_present(flmz_slice) {
                Ok(uncomp) => decompressed = uncomp,
                Err(err) => {
                    tracing::debug!(
                        ?err,
                        "full FLMZ decompress failed; attempting partial zlib salvage"
                    );
                    if let Some(zlib_payload) = flmz_slice.get(8..) {
                        let mut z = flate2::read::ZlibDecoder::new(zlib_payload);
                        if let Err(z_err) = z
                            .by_ref()
                            .take(MAX_HANDOFF_DECOMPRESSED_BYTES as u64)
                            .read_to_end(&mut decompressed)
                        {
                            tracing::debug!(error = %z_err, "partial zlib decompression in salvage_from_handoff_uri");
                        }
                    }
                }
            }
        }
        if decompressed.is_empty() {
            decompressed = if flmz_slice.starts_with(b"{") {
                flmz_slice.to_vec()
            } else {
                decoded
            };
        }
        match serde_json::from_slice::<Self>(&decompressed) {
            Ok(mut cap) => {
                normalize_capsule(&mut cap);
                return Ok(cap);
            }
            Err(err) => {
                tracing::warn!(error = %err, "decompressed handoff capsule is not whole-JSON valid; carving inner ConversationTree");
            }
        }
        let carved = crate::db_recovery::carve_records_from_corrupt_bytes(&decompressed, None);
        if let Some((_, tree)) = carved.trees.into_iter().next() {
            let summary = tree.summary();
            let mut cap = Self {
                version: HANDOFF_CAPSULE_VERSION,
                exported_at_ms: crate::scripts::now_unix_ms(),
                summary,
                tree,
                pending_decisions: Vec::new(),
                subagent_snapshots: carved.subagent_states,
                bookmarks: carved.bookmarks,
            };
            normalize_capsule(&mut cap);
            return Ok(cap);
        }
        Err(ChatError::InvalidArgument {
            reason: "corrupted handoff URI contained no recoverable conversation tree".to_owned(),
        })
    }
}

/// Normalizes internal collections into canonical deterministic order.
///
/// Sorts and deduplicates node `children`, `pending_decisions`, `bookmarks`, and
/// `subagent_snapshots` so CRDT merge operations satisfy strict idempotence,
/// commutativity, and associativity.
pub fn normalize_capsule(capsule: &mut ConversationHandoffCapsule) {
    for node in capsule.tree.nodes.values_mut() {
        node.children.sort_by(|a, b| a.as_str().cmp(b.as_str()));
        node.children.dedup();
    }
    capsule.pending_decisions.sort_by(|a, b| {
        a.decision_id.cmp(&b.decision_id).then_with(|| {
            std::cmp::Reverse(a.created_at_ms).cmp(&std::cmp::Reverse(b.created_at_ms))
        })
    });
    capsule
        .pending_decisions
        .dedup_by(|a, b| a.decision_id == b.decision_id);
    capsule
        .bookmarks
        .sort_by(|a, b| a.id.as_str().cmp(b.id.as_str()));
    capsule.bookmarks.dedup_by(|a, b| a.id == b.id);
    capsule
        .subagent_snapshots
        .sort_by(|a, b| a.subagent_id.cmp(&b.subagent_id));
    capsule
        .subagent_snapshots
        .dedup_by(|a, b| a.subagent_id == b.subagent_id);
    capsule.summary.message_count = capsule.tree.nodes.len();
    if capsule.tree.created_at > 0 {
        capsule.summary.created_at = capsule.tree.created_at;
    }
    if capsule.summary.last_activity_at_ms == 0 {
        capsule.summary.last_activity_at_ms = capsule.summary.updated_at.saturating_mul(1000);
    }
    let eff_ms = capsule.summary.effective_activity_ms();
    capsule.summary.updated_at = capsule.tree.updated_at.max(eff_ms.div_euclid(1000));
    if let Some(dec) = capsule
        .pending_decisions
        .iter()
        .max_by_key(|d| (d.created_at_ms, &d.decision_id))
    {
        capsule.summary.live_state = ConversationLiveState::AwaitingDecision {
            decision: dec.decision.clone(),
            since_ms: dec.created_at_ms,
        };
        capsule.summary.unread_badge = UnreadBadgeKind::DecisionRequired;
        capsule.summary.last_message_preview = Some(dec.decision.summary_text());
    } else if matches!(
        capsule.summary.live_state,
        ConversationLiveState::AwaitingDecision { .. }
    ) {
        capsule.summary.live_state = ConversationLiveState::Idle;
        if capsule.summary.unread_badge == UnreadBadgeKind::DecisionRequired {
            capsule.summary.unread_badge = if capsule.summary.unread_turn_count > 0 {
                UnreadBadgeKind::CompletedUnread
            } else {
                UnreadBadgeKind::None
            };
        }
    }
}

/// Total ordering key comparing two capsules to select the `MergeKeepNewer` winner for scalar cursor
/// and decision state.
fn capsule_recency_rank(
    c: &ConversationHandoffCapsule,
) -> (u64, u64, u64, usize, String, String, String, String, String) {
    let cursor_str = match &c.tree.cursor {
        Some(id) => id.as_str().to_owned(),
        None => String::new(),
    };
    let decision_key = c
        .pending_decisions
        .iter()
        .map(|d| format!("{}:{}", d.decision_id, d.created_at_ms))
        .collect::<Vec<_>>()
        .join(",");
    (
        c.summary.effective_activity_ms(),
        c.exported_at_ms,
        c.tree.updated_at,
        c.tree.nodes.len(),
        cursor_str,
        decision_key,
        c.summary.title.clone(),
        c.tree.title.clone(),
        c.summary.id.as_str().to_owned(),
    )
}

fn node_merge_rank(
    node: &crate::tree::MessageNode,
) -> (u64, String, String, usize, &str, &str, &str) {
    (
        node.created_at,
        node.content_text(),
        node.reasoning_text(),
        node.message.content.len(),
        node.id.as_str(),
        node.branch_id.as_str(),
        node.checkpoint_id.as_deref().unwrap_or(""),
    )
}

fn merge_dag_nodes(
    a: &ConversationTree,
    b: &ConversationTree,
) -> HashMap<MessageId, crate::tree::MessageNode> {
    let mut merged_nodes = HashMap::new();
    for (id, node_a) in &a.nodes {
        if let Some(node_b) = b.nodes.get(id) {
            let mut chosen = if node_merge_rank(node_a) >= node_merge_rank(node_b) {
                node_a.clone()
            } else {
                node_b.clone()
            };
            let mut children: Vec<MessageId> = node_a
                .children
                .iter()
                .chain(node_b.children.iter())
                .cloned()
                .collect();
            children.sort_by(|x, y| x.as_str().cmp(y.as_str()));
            children.dedup();
            chosen.children = children;
            merged_nodes.insert(id.clone(), chosen);
        } else {
            merged_nodes.insert(id.clone(), node_a.clone());
        }
    }
    for (id, node_b) in &b.nodes {
        if !merged_nodes.contains_key(id) {
            merged_nodes.insert(id.clone(), node_b.clone());
        }
    }
    merged_nodes
}

/// Reconciles two [`ConversationHandoffCapsule`] instances for the same conversation.
///
/// Uses CRDT DAG union for message nodes and `MergeKeepNewer` for scalar state (`cursor`,
/// `live_state`, `pending_decisions`).
///
/// Guarantees:
/// - **Idempotence**: `merge(A, A) == A`
/// - **Commutativity**: `merge(A, B) == merge(B, A)`
/// - **Associativity**: `merge(merge(A, B), C) == merge(A, merge(B, C))`
/// - **Zero Node Loss**: Every `MessageId` present in `local` or `remote` is preserved in the merged tree.
///
/// # Errors
/// Returns [`ChatError::InvalidArgument`] if `local` and `remote` belong to different conversations.
pub fn merge_handoff_capsules(
    local: &ConversationHandoffCapsule,
    remote: &ConversationHandoffCapsule,
) -> Result<ConversationHandoffCapsule, ChatError> {
    if local.summary.id != remote.summary.id {
        return Err(ChatError::InvalidArgument {
            reason: format!(
                "cannot merge handoff capsules for different conversations: `{}` vs `{}`",
                local.summary.id.as_str(),
                remote.summary.id.as_str()
            ),
        });
    }

    let mut a = local.clone();
    let mut b = remote.clone();
    normalize_capsule(&mut a);
    normalize_capsule(&mut b);

    let (newer, older) = if capsule_recency_rank(&a) >= capsule_recency_rank(&b) {
        (&a, &b)
    } else {
        (&b, &a)
    };

    let merged_nodes = merge_dag_nodes(&a.tree, &b.tree);
    let created_at = match (a.tree.created_at, b.tree.created_at) {
        (0, x) | (x, 0) => x,
        (x, y) => x.min(y),
    };
    let updated_at = a.tree.updated_at.max(b.tree.updated_at);
    let last_activity_at_ms = a
        .summary
        .effective_activity_ms()
        .max(b.summary.effective_activity_ms());
    let last_read_at_ms = a.summary.last_read_at_ms.max(b.summary.last_read_at_ms);

    let mut merged_tree = newer.tree.clone();
    merged_tree.nodes = merged_nodes;
    if merged_tree.root.is_none() {
        merged_tree.root.clone_from(&older.tree.root);
    }
    merged_tree.created_at = created_at;
    merged_tree.updated_at = updated_at;
    if merged_tree.cursor.is_none() {
        merged_tree.cursor.clone_from(&older.tree.cursor);
    }
    merged_tree.branch_counter = a.tree.branch_counter.max(b.tree.branch_counter);
    for (msg_id, group) in &older.tree.ensemble_turns {
        merged_tree
            .ensemble_turns
            .entry(msg_id.clone())
            .or_insert_with(|| group.clone());
    }

    let pending_decisions = newer.pending_decisions.clone();
    let mut merged_summary = newer.summary.clone();
    merged_summary.created_at = created_at;
    merged_summary.updated_at = updated_at.max(last_activity_at_ms.div_euclid(1000));
    merged_summary.last_activity_at_ms = last_activity_at_ms;
    merged_summary.last_read_at_ms = last_read_at_ms;
    merged_summary.is_pinned = a.summary.is_pinned || b.summary.is_pinned;
    merged_summary.message_count = merged_tree.nodes.len();

    let mut bookmarks: Vec<BookmarkEntry> = newer
        .bookmarks
        .iter()
        .chain(older.bookmarks.iter())
        .cloned()
        .collect();
    bookmarks.sort_by(|x, y| x.id.as_str().cmp(y.id.as_str()));
    bookmarks.dedup_by(|x, y| x.id == y.id);

    let mut subagent_snapshots: Vec<SubagentStateSnapshot> = newer
        .subagent_snapshots
        .iter()
        .chain(older.subagent_snapshots.iter())
        .cloned()
        .collect();
    subagent_snapshots.sort_by(|x, y| x.subagent_id.cmp(&y.subagent_id));
    subagent_snapshots.dedup_by(|x, y| x.subagent_id == y.subagent_id);

    let mut result = ConversationHandoffCapsule {
        version: HANDOFF_CAPSULE_VERSION,
        exported_at_ms: a.exported_at_ms.max(b.exported_at_ms),
        summary: merged_summary,
        tree: merged_tree,
        pending_decisions,
        subagent_snapshots,
        bookmarks,
    };
    normalize_capsule(&mut result);
    Ok(result)
}

#[cfg(test)]
mod tests {
    use flm_agent::ContentPart;

    use super::*;
    use crate::{
        ensemble::{EnsembleBranchSpec, EnsembleTurnGroup},
        overview::PendingDecisionKind,
        types::{BranchId, ConversationId, PresetId, TurnId},
    };

    #[test]
    fn test_small_uncompressed_handoff_uri_roundtrip_and_invalid_payload_rejection() {
        let conv_id = ConversationId::new("c");
        let mut tree = ConversationTree::new(conv_id, PresetId::new("p"));
        tree.title = String::new();
        tree.created_at = 1;
        tree.updated_at = 1;
        let summary = tree.summary();
        let mut capsule = ConversationHandoffCapsule {
            version: HANDOFF_CAPSULE_VERSION,
            exported_at_ms: 1000,
            summary,
            tree,
            pending_decisions: Vec::new(),
            subagent_snapshots: Vec::new(),
            bookmarks: Vec::new(),
        };
        normalize_capsule(&mut capsule);

        let uri = capsule.to_handoff_uri().expect("encode URI");
        let decoded = ConversationHandoffCapsule::from_handoff_uri(&uri).expect("decode URI");
        assert_eq!(decoded, capsule);

        let bad_payload = b"not_flmz_and_not_json_object_bytes";
        let digest = Sha256::digest(bad_payload);
        let mut env = bad_payload.to_vec();
        env.extend_from_slice(digest.as_slice());
        let bad_uri = format!("{HANDOFF_URI_PREFIX}{}", URL_SAFE_NO_PAD.encode(&env));
        assert!(ConversationHandoffCapsule::from_handoff_uri(&bad_uri).is_err());
    }

    #[test]
    fn test_pending_decisions_dedup_keeps_newest_and_commutative_tie_merge() {
        let conv_id = ConversationId::new("conv_tie");
        let mut tree_a = ConversationTree::new(conv_id.clone(), PresetId::new("default"));
        tree_a.created_at = 100;
        tree_a.updated_at = 200;
        tree_a.title = "Title Alpha".to_owned();
        let msg_id = tree_a.append_assistant_placeholder(None).expect("msg");
        if let Some(n) = tree_a.nodes.get_mut(&msg_id) {
            n.created_at = 150;
            n.message.content = vec![
                ContentPart::Reasoning("reasoning_a".to_owned()),
                ContentPart::Text("same_text".to_owned()),
            ];
        }

        let mut tree_b = tree_a.clone();
        tree_b.title = "Title Beta".to_owned();
        if let Some(n) = tree_b.nodes.get_mut(&msg_id) {
            n.message.content = vec![
                ContentPart::Reasoning("reasoning_b".to_owned()),
                ContentPart::Text("same_text".to_owned()),
            ];
        }
        let ens_group = EnsembleTurnGroup::new(
            TurnId::new("t_ens"),
            msg_id.clone(),
            flm_vcs::engine::CommitId("c0".to_owned()),
            &[EnsembleBranchSpec {
                branch_id: BranchId::new("b1"),
                agent_role: "Auditor".to_owned(),
                model_override: None,
                system_prompt_override: None,
            }],
        );
        tree_a.ensemble_turns.insert(msg_id.clone(), ens_group);

        let dec_old = PendingDecisionRecord::new(
            conv_id.clone(),
            PendingDecisionKind::UserQuestion {
                question_id: "q1".to_owned(),
                prompt: "Old question?".to_owned(),
                options: vec!["A".to_owned()],
                allow_freeform: true,
            },
            1_000,
            None,
        );
        let dec_new = PendingDecisionRecord::new(
            conv_id,
            PendingDecisionKind::UserQuestion {
                question_id: "q1".to_owned(),
                prompt: "Updated question?".to_owned(),
                options: vec!["B".to_owned()],
                allow_freeform: true,
            },
            5_000,
            None,
        );

        let mut cap_a = ConversationHandoffCapsule {
            version: HANDOFF_CAPSULE_VERSION,
            exported_at_ms: 200_000,
            summary: tree_a.summary(),
            tree: tree_a,
            pending_decisions: vec![dec_old, dec_new],
            subagent_snapshots: Vec::new(),
            bookmarks: Vec::new(),
        };
        normalize_capsule(&mut cap_a);
        assert_eq!(cap_a.pending_decisions.len(), 1);
        assert_eq!(cap_a.pending_decisions[0].created_at_ms, 5_000);

        let mut cap_b = ConversationHandoffCapsule {
            version: HANDOFF_CAPSULE_VERSION,
            exported_at_ms: 200_000,
            summary: tree_b.summary(),
            tree: tree_b,
            pending_decisions: cap_a.pending_decisions.clone(),
            subagent_snapshots: Vec::new(),
            bookmarks: Vec::new(),
        };
        normalize_capsule(&mut cap_b);

        let ab = merge_handoff_capsules(&cap_a, &cap_b).expect("merge(a, b)");
        let ba = merge_handoff_capsules(&cap_b, &cap_a).expect("merge(b, a)");
        assert_eq!(ab, ba, "merge_handoff_capsules must be commutative on ties");
        assert!(
            ab.tree.ensemble_turns.contains_key(&msg_id),
            "merged tree must union ensemble_turns from older capsule"
        );
    }
}
