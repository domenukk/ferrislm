//! Conversation tree navigation, cursor traversal, validation invariants, and artifact management.

use std::collections::HashSet;

use flm_agent::Message;

use crate::{
    error::ChatError,
    tree::{ConversationTree, MessageNode},
    types::{BranchId, ConversationSummary, DEFAULT_BRANCH_ID, MessageId, current_timestamp_secs},
};

impl ConversationTree {
    /// Records a pre-mutation [`flm_vcs::CheckpointId`] hex string on `node_id` (`L78.C.1`).
    /// # Errors
    /// Returns [`ChatError::NodeNotFound`] if `node_id` is not in the tree.
    pub fn set_node_checkpoint_id(
        &mut self,
        node_id: &MessageId,
        checkpoint_id: String,
    ) -> Result<(), ChatError> {
        let node = self
            .nodes
            .get_mut(node_id)
            .ok_or_else(|| ChatError::NodeNotFound {
                id: node_id.clone(),
            })?;
        node.checkpoint_id = Some(checkpoint_id.clone());
        node.message.meta.checkpoint_id = Some(checkpoint_id);
        Ok(())
    }

    /// Switches the active branch cursor to the deepest leaf following `target_node_id`.
    /// # Errors
    /// Returns [`ChatError`] if `target_node_id` does not exist.
    pub fn switch_branch(&mut self, target_node_id: &MessageId) -> Result<(), ChatError> {
        if !self.nodes.contains_key(target_node_id) {
            return Err(ChatError::NodeNotFound {
                id: target_node_id.clone(),
            });
        }

        let mut curr = target_node_id.clone();
        while let Some(node) = self.nodes.get(&curr) {
            if let Some(last_child) = node.children.last() {
                curr = last_child.clone();
            } else {
                break;
            }
        }

        self.cursor = Some(curr);
        self.updated_at = current_timestamp_secs();
        Ok(())
    }

    /// Switches the active branch cursor to the deepest leaf belonging to `target_branch_id`.
    /// # Errors
    /// Returns [`ChatError::BranchNotFound`] if no node belongs to `target_branch_id`.
    pub fn switch_to_branch(&mut self, target_branch_id: &BranchId) -> Result<(), ChatError> {
        if self.nodes.is_empty() && target_branch_id.as_str() == DEFAULT_BRANCH_ID {
            self.cursor = None;
            self.updated_at = current_timestamp_secs();
            return Ok(());
        }

        let matching_nodes: Vec<&MessageNode> = self
            .nodes
            .values()
            .filter(|n| n.branch_id == *target_branch_id)
            .collect();
        if matching_nodes.is_empty() {
            return Err(ChatError::BranchNotFound {
                id: target_branch_id.clone(),
            });
        }

        let target_branch_str = target_branch_id.as_str();

        let mut best: Option<&MessageNode> = None;
        for &node in &matching_nodes {
            let is_leaf_in_branch = node.children.is_empty()
                || !node.children.iter().any(|c_id| {
                    self.nodes
                        .get(c_id)
                        .is_some_and(|c| c.branch_id.as_str() == target_branch_str)
                });
            if is_leaf_in_branch {
                if let Some(curr_best) = best {
                    if node.created_at >= curr_best.created_at {
                        best = Some(node);
                    }
                } else {
                    best = Some(node);
                }
            }
        }

        let target_node = match best {
            Some(n) => n,
            None => matching_nodes
                .first()
                .copied()
                .ok_or_else(|| ChatError::BranchNotFound {
                    id: target_branch_id.clone(),
                })?,
        };

        self.cursor = Some(target_node.id.clone());
        self.updated_at = current_timestamp_secs();
        Ok(())
    }

    /// Sets the leaf cursor directly to a specified node.
    /// # Errors
    /// Returns [`ChatError`] if `node_id` does not exist.
    pub fn set_cursor(&mut self, node_id: MessageId) -> Result<(), ChatError> {
        if !self.nodes.contains_key(&node_id) {
            return Err(ChatError::NodeNotFound { id: node_id });
        }
        self.cursor = Some(node_id);
        self.updated_at = current_timestamp_secs();
        Ok(())
    }

    /// Steps back `turns` conversational turns from `start_cursor` (`Role::Assistant` + parent `Role::User`
    /// pairs, or single nodes when unpaired), returning `(new_cursor, message_nodes_stepped)`.
    #[must_use]
    pub fn step_cursor_back_turns(
        &self,
        start_cursor: Option<&MessageId>,
        turns: usize,
    ) -> (Option<MessageId>, usize) {
        let mut cur = start_cursor.cloned();
        let mut stepped_nodes = 0usize;
        for _ in 0..turns {
            let Some(cid) = cur.clone() else {
                break;
            };
            let Some(node) = self.nodes.get(&cid) else {
                cur = None;
                break;
            };
            let parent_id = node.parent.clone();
            stepped_nodes = stepped_nodes.saturating_add(1);
            if node.message.role == flm_agent::Role::Assistant
                && let Some(ref pid) = parent_id
                && let Some(parent_node) = self.nodes.get(pid)
                && parent_node.message.role == flm_agent::Role::User
            {
                cur.clone_from(&parent_node.parent);
                stepped_nodes = stepped_nodes.saturating_add(1);
            } else {
                cur = parent_id;
            }
        }
        (cur, stepped_nodes)
    }

    /// Traces the linear message history from root down to the active cursor.
    #[must_use]
    pub fn path_to_cursor(&self) -> Vec<&MessageNode> {
        let Some(cursor_id) = &self.cursor else {
            return Vec::new();
        };
        match self.path_to_node(cursor_id) {
            Ok(path) => path,
            Err(err) => {
                tracing::warn!("failed resolving path to cursor '{cursor_id}': {err}");
                Vec::new()
            }
        }
    }

    /// Traces the linear message path from root down to a specific node.
    /// # Errors
    /// Returns [`ChatError`] if `node_id` does not exist.
    pub fn path_to_node(&self, node_id: &MessageId) -> Result<Vec<&MessageNode>, ChatError> {
        let mut path = Vec::new();
        let mut curr = Some(node_id.clone());
        let mut visited = HashSet::new();

        while let Some(id) = curr.take() {
            if !visited.insert(id.clone()) {
                return Err(ChatError::Internal {
                    details: "detected cycle in conversation tree".to_owned(),
                });
            }
            let node = self
                .nodes
                .get(&id)
                .ok_or_else(|| ChatError::NodeNotFound { id: id.clone() })?;
            path.push(node);
            curr.clone_from(&node.parent);
        }

        path.reverse();
        Ok(path)
    }

    /// Returns the linear list of messages along the active cursor path.
    #[must_use]
    pub fn active_messages(&self) -> Vec<Message> {
        self.path_to_cursor()
            .into_iter()
            .map(|n| n.message.clone())
            .collect()
    }

    fn root_siblings_sorted(&self) -> Vec<&MessageNode> {
        let mut roots: Vec<&MessageNode> =
            self.nodes.values().filter(|n| n.parent.is_none()).collect();
        roots.sort_by(|a, b| {
            a.created_at
                .cmp(&b.created_at)
                .then_with(|| branch_order_key(&a.branch_id).cmp(&branch_order_key(&b.branch_id)))
                .then_with(|| a.id.cmp(&b.id))
        });
        roots
    }

    /// Returns sibling index and total siblings count for a given message (`‹ i/total ›`).
    /// # Errors
    /// Returns [`ChatError`] if `msg_id` does not exist.
    pub fn sibling_info(&self, msg_id: &MessageId) -> Result<(usize, usize), ChatError> {
        let node = self
            .nodes
            .get(msg_id)
            .ok_or_else(|| ChatError::NodeNotFound { id: msg_id.clone() })?;

        if let Some(parent_id) = &node.parent {
            let parent_node = self
                .nodes
                .get(parent_id)
                .ok_or_else(|| ChatError::NodeNotFound {
                    id: parent_id.clone(),
                })?;
            let idx = parent_node
                .children
                .iter()
                .position(|c| c == msg_id)
                .ok_or_else(|| ChatError::Internal {
                    details: format!(
                        "message '{msg_id}' not found in parent '{parent_id}' children"
                    ),
                })?;
            Ok((idx.saturating_add(1), parent_node.children.len().max(1)))
        } else {
            let roots = self.root_siblings_sorted();
            let idx =
                roots
                    .iter()
                    .position(|n| n.id == *msg_id)
                    .ok_or_else(|| ChatError::Internal {
                        details: format!("root message '{msg_id}' not found in roots list"),
                    })?;
            Ok((idx.saturating_add(1), roots.len().max(1)))
        }
    }

    /// Returns the list of sibling message IDs for a message.
    /// # Errors
    /// Returns [`ChatError`] if `msg_id` does not exist.
    pub fn siblings(&self, msg_id: &MessageId) -> Result<Vec<MessageId>, ChatError> {
        let node = self
            .nodes
            .get(msg_id)
            .ok_or_else(|| ChatError::NodeNotFound { id: msg_id.clone() })?;

        if let Some(parent_id) = &node.parent {
            let parent_node = self
                .nodes
                .get(parent_id)
                .ok_or_else(|| ChatError::NodeNotFound {
                    id: parent_id.clone(),
                })?;
            Ok(parent_node.children.clone())
        } else {
            let roots = self.root_siblings_sorted();
            Ok(roots.into_iter().map(|n| n.id.clone()).collect())
        }
    }

    fn validate_node_parent_child_links(&self) -> Result<(), ChatError> {
        for (id, node) in &self.nodes {
            if node.id != *id {
                return Err(ChatError::Internal {
                    details: format!("node key '{id}' does not match inner id '{}'", node.id),
                });
            }
            if let Some(parent_id) = &node.parent {
                let parent_node = self
                    .nodes
                    .get(parent_id)
                    .ok_or_else(|| ChatError::Internal {
                        details: format!("node '{id}' points to missing parent '{parent_id}'"),
                    })?;
                if !parent_node.children.contains(id) {
                    return Err(ChatError::Internal {
                        details: format!(
                            "parent '{parent_id}' children list does not contain child '{id}'"
                        ),
                    });
                }
            }
            for child_id in &node.children {
                let child_node = self
                    .nodes
                    .get(child_id)
                    .ok_or_else(|| ChatError::Internal {
                        details: format!("node '{id}' lists missing child '{child_id}'"),
                    })?;
                if child_node.parent.as_ref() != Some(id) {
                    return Err(ChatError::Internal {
                        details: format!(
                            "child '{child_id}' parent link does not match parent '{id}'"
                        ),
                    });
                }
            }
        }
        Ok(())
    }

    /// Validates all bidirectional tree invariants (no cycles, parent-child consistency).
    /// # Errors
    /// Returns [`ChatError`] if any structural invariant is violated.
    pub fn validate_invariants(&self) -> Result<(), ChatError> {
        if let Some(root_id) = &self.root {
            let root_node = self.nodes.get(root_id).ok_or_else(|| ChatError::Internal {
                details: format!("root '{root_id}' is missing from nodes table"),
            })?;
            if root_node.parent.is_some() {
                return Err(ChatError::Internal {
                    details: format!("root '{root_id}' must not have a parent link"),
                });
            }
        }

        if let Some(cursor_id) = &self.cursor
            && !self.nodes.contains_key(cursor_id)
        {
            return Err(ChatError::Internal {
                details: format!("cursor '{cursor_id}' is missing from nodes table"),
            });
        }

        self.validate_node_parent_child_links()?;

        if let Some(cursor_id) = &self.cursor {
            self.path_to_node(cursor_id)?;
        }

        Ok(())
    }

    /// Returns the total number of message nodes across all branches in the tree.
    #[must_use]
    pub fn total_message_count(&self) -> usize {
        self.nodes.len()
    }

    /// Returns the active branch ID corresponding to the cursor, or the default root branch.
    #[must_use]
    pub fn active_branch(&self) -> BranchId {
        if let Some(cursor_id) = &self.cursor
            && let Some(node) = self.nodes.get(cursor_id)
        {
            node.branch_id.clone()
        } else {
            BranchId::new(DEFAULT_BRANCH_ID)
        }
    }

    /// Extracts lightweight summary metadata for indexing and listing.
    #[must_use]
    pub fn summary(&self) -> ConversationSummary {
        let path = self.path_to_cursor();
        let mut last_message_preview = None;
        let mut fallback_preview = None;
        let mut latest_node_secs = self.updated_at;
        for node in path.into_iter().rev() {
            latest_node_secs = latest_node_secs.max(node.created_at);
            if last_message_preview.is_none()
                && let Some((preview, is_raw_json_tool)) = Self::node_preview_text_classified(node)
            {
                if is_raw_json_tool {
                    if fallback_preview.is_none() {
                        fallback_preview = Some(preview);
                    }
                } else {
                    last_message_preview = Some(preview);
                }
            }
        }
        let last_message_preview = last_message_preview.or(fallback_preview);
        ConversationSummary {
            id: self.conversation_id.clone(),
            title: self.title.clone(),
            created_at: self.created_at,
            updated_at: latest_node_secs,
            message_count: self.nodes.len(),
            active_branch: self.active_branch(),
            preset: self.preset.clone(),
            last_activity_at_ms: latest_node_secs.saturating_mul(1000),
            is_pinned: false,
            is_archived: false,
            live_state: crate::overview::ConversationLiveState::Idle,
            unread_badge: crate::overview::UnreadBadgeKind::None,
            unread_turn_count: 0,
            last_read_at_ms: 0,
            last_message_preview,
            last_read_message_id: None,
            total_prompt_tokens: self.stats.total_prompt_tokens,
            total_completion_tokens: self.stats.total_completion_tokens,
            tokens_per_second: f32_round_to_u32(self.stats.avg_decode_tok_s),
            ttft_ms: f32_round_to_u32(self.stats.avg_ttft_ms),
        }
    }

    fn looks_like_raw_json_payload(trimmed: &str) -> bool {
        (trimmed.starts_with('{') && trimmed.contains(':'))
            || (trimmed.starts_with('[') && (trimmed.contains('{') || trimmed.ends_with(']')))
            || trimmed.starts_with("<inbox_batch>")
            || trimmed.starts_with("<tool_call>")
            || trimmed.starts_with("[tool_call]")
    }

    fn strip_inline_tool_call_envelopes(raw: &str) -> (String, Option<String>) {
        const OPEN_XML: &str = "<tool_call>";
        const CLOSE_XML: &str = "</tool_call>";
        const OPEN_BRACKET: &str = "[tool_call]";
        const CLOSE_BRACKET: &str = "[/tool_call]";

        if !raw.contains(OPEN_XML) && !raw.contains(OPEN_BRACKET) {
            return (raw.to_owned(), None);
        }
        let mut cleaned = String::with_capacity(raw.len());
        let mut last_tool_name: Option<String> = None;
        let mut cursor = raw;

        while !cursor.is_empty() {
            let next_xml = cursor.find(OPEN_XML).map(|i| (i, OPEN_XML, CLOSE_XML));
            let next_brk = cursor
                .find(OPEN_BRACKET)
                .map(|i| (i, OPEN_BRACKET, CLOSE_BRACKET));
            let next_tag = match (next_xml, next_brk) {
                (Some(a), Some(b)) => {
                    if a.0 <= b.0 {
                        Some(a)
                    } else {
                        Some(b)
                    }
                }
                (Some(a), None) => Some(a),
                (None, Some(b)) => Some(b),
                (None, None) => None,
            };
            let Some((start_idx, open_tag, close_tag)) = next_tag else {
                cleaned.push_str(cursor);
                break;
            };
            cleaned.push_str(&cursor[..start_idx]);
            let inner_and_rest = &cursor[start_idx + open_tag.len()..];
            let (inner, after) = match inner_and_rest.find(close_tag) {
                Some(end_idx) => (
                    &inner_and_rest[..end_idx],
                    &inner_and_rest[end_idx + close_tag.len()..],
                ),
                None => (inner_and_rest, ""),
            };
            if let Some(name_key) = inner.find("\"name\"") {
                let after_key = &inner[name_key + "\"name\"".len()..];
                if let Some(colon) = after_key.find(':') {
                    let val_part = after_key[colon + 1..].trim_start();
                    if let Some(rest_q) = val_part.strip_prefix('"')
                        && let Some(end_q) = rest_q.find('"')
                    {
                        let extracted = rest_q[..end_q].trim();
                        if !extracted.is_empty() {
                            last_tool_name = Some(extracted.to_owned());
                        }
                    }
                }
            }
            cursor = after;
        }
        (cleaned, last_tool_name)
    }

    fn summarize_inbox_batch_preview(trimmed: &str) -> Option<String> {
        #[derive(serde::Deserialize)]
        struct InboxEventOutputWindowWire {
            #[serde(default)]
            body: String,
        }
        #[derive(serde::Deserialize)]
        struct InboxEventPreviewWire {
            #[serde(default)]
            label: String,
            #[serde(default)]
            topic: String,
            #[serde(default)]
            output_window: Option<InboxEventOutputWindowWire>,
        }

        if !trimmed.starts_with("<inbox_batch>") {
            return None;
        }
        let open_end = trimmed.find('>')?;
        let rest = &trimmed[open_end + 1..];
        let ev_idx = rest.find("<event")?;
        let after_ev_attr = rest[ev_idx..].find('>')?;
        let json_start = ev_idx + after_ev_attr + 1;
        let json_end = rest[json_start..]
            .find("</event>")
            .map_or(rest.len(), |i| json_start + i);
        let payload = rest.get(json_start..json_end)?.trim();
        match serde_json::from_str::<InboxEventPreviewWire>(payload) {
            Ok(parsed) => {
                if let Some(win) = parsed.output_window
                    && !win.body.trim().is_empty()
                {
                    let prefix = if parsed.label.trim().is_empty() {
                        "Event"
                    } else {
                        parsed.label.trim()
                    };
                    return Some(format!("{prefix}: {}", win.body.trim()));
                }
                if !parsed.topic.trim().is_empty() {
                    return Some(format!("Event: {}", parsed.topic.trim()));
                }
                if !parsed.label.trim().is_empty() {
                    return Some(format!("Event: {}", parsed.label.trim()));
                }
            }
            Err(err) => {
                tracing::trace!(error = %err, "non-JSON inbox_batch event payload in preview");
            }
        }
        Some("Background event".to_owned())
    }

    fn node_preview_text_classified(node: &MessageNode) -> Option<(String, bool)> {
        let is_tool_role = node.message.role == flm_agent::Role::Tool;
        let text = node.content_text();
        let trimmed = text.trim();
        if !trimmed.is_empty() {
            if let Some(inbox_summary) = Self::summarize_inbox_batch_preview(trimmed) {
                return Some((crate::overview::truncate_preview(&inbox_summary), true));
            }
            let (stripped, extracted_tool) = Self::strip_inline_tool_call_envelopes(trimmed);
            let stripped_trim = stripped.trim();
            if !stripped_trim.is_empty() {
                let is_raw_json = is_tool_role && Self::looks_like_raw_json_payload(stripped_trim);
                return Some((
                    crate::overview::truncate_preview(stripped_trim),
                    is_raw_json,
                ));
            }
            if let Some(tool_name) = extracted_tool {
                return Some((
                    crate::overview::truncate_preview(&format!("Ran {tool_name}")),
                    true,
                ));
            }
        }
        for part in node.message.content.iter().rev() {
            match part {
                flm_agent::ContentPart::Text(t) if !t.trim().is_empty() => {
                    let t_trim = t.trim();
                    if let Some(inbox_summary) = Self::summarize_inbox_batch_preview(t_trim) {
                        return Some((crate::overview::truncate_preview(&inbox_summary), true));
                    }
                    let (stripped, extracted_tool) = Self::strip_inline_tool_call_envelopes(t_trim);
                    let stripped_trim = stripped.trim();
                    if !stripped_trim.is_empty() {
                        let is_raw_json =
                            is_tool_role && Self::looks_like_raw_json_payload(stripped_trim);
                        return Some((
                            crate::overview::truncate_preview(stripped_trim),
                            is_raw_json,
                        ));
                    }
                    if let Some(tool_name) = extracted_tool {
                        return Some((
                            crate::overview::truncate_preview(&format!("Ran {tool_name}")),
                            true,
                        ));
                    }
                }
                flm_agent::ContentPart::Reasoning(r) if !r.trim().is_empty() => {
                    return Some((crate::overview::truncate_preview(r.trim()), false));
                }
                flm_agent::ContentPart::ToolCall { name, .. } if !name.trim().is_empty() => {
                    return Some((
                        crate::overview::truncate_preview(&format!("Ran {}", name.trim())),
                        true,
                    ));
                }
                flm_agent::ContentPart::ToolResult { output, .. } if !output.trim().is_empty() => {
                    let out_trim = output.trim();
                    let is_raw_json = Self::looks_like_raw_json_payload(out_trim);
                    return Some((crate::overview::truncate_preview(out_trim), is_raw_json));
                }
                _ => {}
            }
        }
        node.attachments
            .first()
            .map(|att| (crate::overview::truncate_preview(&att.name), false))
    }

    /// Returns the set of all attachment SHA-256 hashes referenced across all nodes in this tree.
    #[must_use]
    pub fn referenced_attachment_hashes(&self) -> HashSet<String> {
        let mut hashes = HashSet::new();
        for node in self.nodes.values() {
            for att in &node.attachments {
                hashes.insert(att.hash.clone());
            }
        }
        hashes
    }

    /// Records or updates an artifact in this conversation tree, returning the updated version number.
    pub fn record_artifact(
        &mut self,
        id: &str,
        kind: crate::artifact::ArtifactKind,
        title: &str,
        content: &str,
        timestamp_ms: i64,
    ) -> u32 {
        let rec = self
            .artifacts
            .upsert_version(id, kind, title, content, timestamp_ms);
        rec.current_version
    }

    /// Retrieves an artifact by ID.
    #[must_use]
    pub fn get_artifact(&self, id: &str) -> Option<&crate::artifact::ArtifactRecord> {
        self.artifacts.get(id)
    }

    /// Returns all artifacts attached to this conversation.
    #[must_use]
    pub fn list_artifacts(&self) -> Vec<&crate::artifact::ArtifactRecord> {
        self.artifacts.list()
    }

    /// Scrubs the active version of an artifact by ID (`ChatError::MalformedId` if missing).
    ///
    /// # Errors
    /// Returns [`ChatError`] if the artifact or version does not exist.
    pub fn scrub_artifact_version(&mut self, id: &str, version: u32) -> Result<(), ChatError> {
        self.artifacts.scrub_version(id, version)
    }
}

fn branch_order_key(b: &BranchId) -> (u64, &str) {
    if let Some(num_str) = b.as_str().strip_prefix("b_") {
        match num_str.parse::<u64>() {
            Ok(num) => return (num, ""),
            Err(e) => {
                tracing::trace!("branch id '{b}' suffix is not integer: {e}");
            }
        }
    }
    (u64::MAX, b.as_str())
}

fn f32_round_to_u32(val: f32) -> u32 {
    if !val.is_finite() || val <= 0.0 {
        return 0;
    }
    std::time::Duration::try_from_secs_f32(val.round().max(1.0)).map_or(1, |d| {
        u32::try_from(d.as_secs()).map_or(u32::MAX, |s| s.max(1))
    })
}

#[cfg(test)]
mod preview_tests {
    use super::*;
    use crate::types::{ConversationId, PresetId};

    #[test]
    fn summary_preview_strips_raw_tool_call_json_and_summarizes_inbox_batch()
    -> Result<(), ChatError> {
        let mut tree = ConversationTree::new(
            ConversationId::new("conv_preview_hygiene"),
            PresetId::assistant(),
        );
        tree.append_user_message("Build Kanban board".to_owned(), Vec::new())?;
        tree.append_assistant_message(
            r#"<tool_call>{"id":"call_99","name":"http_request","arguments":{"url":"http://127.0.0.1:8094"}}</tool_call>"#
                .to_owned(),
        )?;
        let summary1 = tree.summary();
        assert_eq!(
            summary1.last_message_preview.as_deref(),
            Some("Build Kanban board"),
            "assistant message containing only raw <tool_call> must yield to real prose preview"
        );

        let mut tree_only_tool = ConversationTree::new(
            ConversationId::new("conv_preview_only_tool"),
            PresetId::assistant(),
        );
        tree_only_tool.append_assistant_message(
            r#"<tool_call>{"id":"call_1","name":"file_write","arguments":{"path":"a.py"}}"#
                .to_owned(),
        )?;
        assert_eq!(
            tree_only_tool.summary().last_message_preview.as_deref(),
            Some("Ran file_write")
        );

        let mut tree_inbox = ConversationTree::new(
            ConversationId::new("conv_preview_inbox"),
            PresetId::assistant(),
        );
        tree_inbox.append_user_message(
            r#"<inbox_batch> <event priority="P3_BackgroundTerminal" id="msg_000001">{"handle":"tmr_0001","label":"timer","is_error":false,"output_window":{"status":"complete_inline","body":"1-second verification reminder"}}</event> </inbox_batch>"#
                .to_owned(),
            Vec::new(),
        )?;
        assert_eq!(
            tree_inbox.summary().last_message_preview.as_deref(),
            Some("timer: 1-second verification reminder")
        );
        Ok(())
    }
}
