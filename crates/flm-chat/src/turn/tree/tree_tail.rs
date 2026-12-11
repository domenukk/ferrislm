//! Submodule `tree_tail` extracted from `tree.rs` (`L113.B`).

pub(super) use super::*;

impl ConversationTree {
    pub(super) fn append_tool_call_delta(
        node: &mut MessageNode,
        id: &crate::types::ToolCallId,
        name: &crate::types::ToolName,
        args_delta: &str,
    ) {
        let mut found = false;
        for part in &mut node.message.content {
            if let ContentPart::ToolCall {
                id: call_id,
                name: existing_name,
                arguments,
                ..
            } = part
                && call_id == id
            {
                if (existing_name == "unknown" || existing_name.is_empty())
                    && name.as_str() != "unknown"
                {
                    *existing_name = name.to_string();
                }
                arguments.push_str(args_delta);
                found = true;
                break;
            }
        }
        if !found {
            node.message.content.push(ContentPart::ToolCall {
                id: id.clone(),
                name: name.to_string(),
                arguments: args_delta.to_owned(),
            });
        }
    }

    pub(super) fn insert_branch_user_node(
        &mut self,
        parent: Option<&MessageId>,
        text: String,
        branch_id: BranchId,
        now: u64,
    ) -> Result<MessageId, ChatError> {
        let new_user_id = MessageId::new(uuid::Uuid::new_v4().to_string());
        let user_message = Message {
            id: new_user_id.clone(),
            role: Role::User,
            content: vec![ContentPart::Text(text)],
            meta: MessageMeta {
                token_count: None,
                model: None,
                created_at: Some(now),
                stats: None,
                parent: parent.cloned(),
                ..Default::default()
            },
        };

        let user_node = MessageNode {
            id: new_user_id.clone(),
            parent: parent.cloned(),
            children: Vec::new(),
            message: user_message,
            branch_id,
            created_at: now,
            attachments: Vec::new(),
            resolved_content_parts: Vec::new(),
            tool_timings: Vec::new(),
            execution_status: None,
            checkpoint_id: None,
            model_binding: None,
        };

        if let Some(parent_id) = parent {
            let parent_node =
                self.nodes
                    .get_mut(parent_id)
                    .ok_or_else(|| ChatError::NodeNotFound {
                        id: (*parent_id).clone(),
                    })?;
            parent_node.children.push(new_user_id.clone());
        }

        let inserted = self.nodes.insert(new_user_id.clone(), user_node);
        debug_assert!(inserted.is_none());
        Ok(new_user_id)
    }

    pub(super) fn insert_branch_assistant_placeholder(
        &mut self,
        parent_user_id: &MessageId,
        branch_id: BranchId,
        now: u64,
    ) -> MessageId {
        let new_asst_id = MessageId::new(uuid::Uuid::new_v4().to_string());
        let asst_message = Message {
            id: new_asst_id.clone(),
            role: Role::Assistant,
            content: Vec::new(),
            meta: MessageMeta {
                token_count: None,
                model: None,
                created_at: Some(now),
                stats: None,
                parent: Some(parent_user_id.clone()),
                ..Default::default()
            },
        };

        let asst_node = MessageNode {
            id: new_asst_id.clone(),
            parent: Some(parent_user_id.clone()),
            children: Vec::new(),
            message: asst_message,
            branch_id,
            created_at: now,
            attachments: Vec::new(),
            resolved_content_parts: Vec::new(),
            tool_timings: Vec::new(),
            execution_status: Some(crate::types::TurnExecutionStatus::Streaming),
            checkpoint_id: None,
            model_binding: None,
        };

        if let Some(user_node_mut) = self.nodes.get_mut(parent_user_id) {
            user_node_mut.children.push(new_asst_id.clone());
        }

        let inserted_asst = self.nodes.insert(new_asst_id.clone(), asst_node);
        debug_assert!(inserted_asst.is_none());
        new_asst_id
    }

    /// Creates a sibling user message branch under the target user message's parent and appends a new assistant placeholder.
    /// Returns `(new_user_msg_id, new_assistant_msg_id)`.
    /// # Errors
    /// Returns [`ChatError`] if `target_user_msg` does not exist.
    pub fn branch_user_message(
        &mut self,
        target_user_msg: &MessageId,
        new_text: String,
    ) -> Result<(MessageId, MessageId), ChatError> {
        let parent = self
            .nodes
            .get(target_user_msg)
            .ok_or_else(|| ChatError::NodeNotFound {
                id: target_user_msg.clone(),
            })?
            .parent
            .clone();

        let now = current_timestamp_secs();
        let new_branch_id = self.next_branch_id();

        let new_user_id =
            self.insert_branch_user_node(parent.as_ref(), new_text, new_branch_id.clone(), now)?;

        let new_asst_id =
            self.insert_branch_assistant_placeholder(&new_user_id, new_branch_id, now);

        self.cursor = Some(new_asst_id.clone());
        self.updated_at = now;

        Ok((new_user_id, new_asst_id))
    }

    /// Removes `target_asst_msg` if it is an empty leaf assistant placeholder node, restoring
    /// the cursor to its parent prompt node and returning its `BranchId`.
    pub fn remove_empty_leaf_assistant_placeholder(
        &mut self,
        target_asst_msg: &MessageId,
    ) -> Option<BranchId> {
        let (is_removable, parent_id, branch_id) = {
            let node = self.nodes.get(target_asst_msg)?;
            let removable = node.message.role == Role::Assistant
                && node.children.is_empty()
                && !node.has_visible_content();
            (removable, node.parent.clone(), node.branch_id.clone())
        };
        if !is_removable {
            return None;
        }
        self.nodes.remove(target_asst_msg);
        if let Some(ref pid) = parent_id
            && let Some(parent_node) = self.nodes.get_mut(pid)
        {
            parent_node.children.retain(|cid| cid != target_asst_msg);
        }
        if self.cursor.as_ref() == Some(target_asst_msg) {
            self.cursor = parent_id;
        }
        Some(branch_id)
    }

    /// Returns `true` if the active cursor points to a node with visible content.
    #[must_use]
    pub fn active_leaf_has_visible_content(&self) -> bool {
        self.cursor
            .as_ref()
            .and_then(|id| self.nodes.get(id))
            .is_some_and(MessageNode::has_visible_content)
    }

    /// Regenerates an assistant message by spawning a new sibling assistant node under the existing user prompt.
    /// If `target_asst_msg` is an empty leaf placeholder (e.g. from an unstarted interrupted or failed turn),
    /// it is replaced in-place on the same branch so no orphan empty sibling branch is left behind.
    /// # Errors
    /// Returns [`ChatError`] if `target_asst_msg` does not exist or has no parent.
    pub fn regenerate_assistant_message(
        &mut self,
        target_asst_msg: &MessageId,
        model: Option<String>,
    ) -> Result<MessageId, ChatError> {
        let parent_id = self
            .nodes
            .get(target_asst_msg)
            .ok_or_else(|| ChatError::NodeNotFound {
                id: target_asst_msg.clone(),
            })?
            .parent
            .clone()
            .ok_or_else(|| ChatError::Internal {
                details: "cannot regenerate assistant message with no parent prompt".to_owned(),
            })?;

        let now = current_timestamp_secs();
        let new_branch_id = self.next_branch_id();
        let new_asst_id = MessageId::new(uuid::Uuid::new_v4().to_string());

        let asst_message = Message {
            id: new_asst_id.clone(),
            role: Role::Assistant,
            content: Vec::new(),
            meta: MessageMeta {
                token_count: None,
                model,
                created_at: Some(now),
                stats: None,
                parent: Some(parent_id.clone()),
                ..Default::default()
            },
        };

        let asst_node = MessageNode {
            id: new_asst_id,
            parent: Some(parent_id),
            children: Vec::new(),
            message: asst_message,
            branch_id: new_branch_id,
            created_at: now,
            attachments: Vec::new(),
            resolved_content_parts: Vec::new(),
            tool_timings: Vec::new(),
            execution_status: Some(crate::types::TurnExecutionStatus::Streaming),
            checkpoint_id: None,
            model_binding: None,
        };

        self.link_and_insert_node(asst_node, now)
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn estimate_kda_state_clones_for_model(
        &self,
        fallback_model_id: Option<&str>,
        shared_tokens: usize,
    ) -> usize {
        if shared_tokens == 0 {
            return 0;
        }
        let resolved_model = self
            .current_model_binding()
            .map(|b| b.model_id.as_str())
            .or_else(|| {
                self.nodes
                    .values()
                    .find_map(|n| n.message.meta.model.as_deref())
            })
            .or(fallback_model_id)
            .unwrap_or("");
        let lower = resolved_model.to_ascii_lowercase();
        let is_pure_attention = lower.contains("llama")
            || lower.contains("mistral")
            || lower.contains("gemma")
            || lower.contains("phi")
            || lower.contains("deepseek")
            || lower.contains("bert")
            || lower.contains("qwen2");
        usize::from(!is_pure_attention)
    }

    /// Forks an independent ongoing conversation from an ensemble branch node (`L112.C.1`).
    ///
    /// Preserves prefix cache tokens up to token $T$, sets the active branch override to the
    /// specified branch, and attaches bidirectional provenance pointers.
    #[cfg(not(target_arch = "wasm32"))]
    #[must_use]
    pub fn fork_conversation_from_node(
        &self,
        target_conv_id: ConversationId,
        branch_id: BranchId,
        shared_kv_tokens: Option<usize>,
    ) -> Self {
        let mut forked = self.clone_ancestor_at_cursor(target_conv_id);
        forked.parent_conversation_id = Some(self.conversation_id.clone());
        forked.forked_from_conversation_id = Some(self.conversation_id.clone());
        if let Some(cursor_id) = self.cursor.clone() {
            forked.set_forked_from_message_id(Some(cursor_id));
        }
        forked.shared_kv_prefix_tokens = shared_kv_tokens;
        forked.fork_cow_metrics = shared_kv_tokens.map(|shared| ForkCowMetrics {
            shared_prefix_tokens: shared,
            mla_page_deep_copies: 0,
            kda_state_clones: self.estimate_kda_state_clones_for_model(None, shared),
        });
        forked.active_branch_override = Some(branch_id);
        forked.title = format!("Fork: {}", self.title);
        forked
    }

    /// Forks a new [`ConversationTree`] from `from_message_id` (or `self.cursor` when `None`),
    /// copying all DAG ancestor nodes up to and including the target message (`L158.B.1`).
    ///
    /// # Errors
    /// Returns [`ChatError::MessageNotFound`] if `from_message_id` is `Some` and does not exist in `self.nodes`.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn fork_conversation_from_message(
        &self,
        target_conv_id: ConversationId,
        from_message_id: Option<MessageId>,
        title: Option<String>,
        shared_kv_tokens: Option<usize>,
    ) -> Result<Self, ChatError> {
        let resolved_target = match from_message_id {
            Some(msg_id) => {
                if !self.nodes.contains_key(&msg_id) {
                    return Err(ChatError::MessageNotFound { id: msg_id });
                }
                Some(msg_id)
            }
            None => self.cursor.clone(),
        };

        let mut forked = self.clone_ancestor_at_cursor(target_conv_id);
        forked.named_branches.clear();

        if let Some(ref target_id) = resolved_target {
            let mut ancestor_chain = Vec::new();
            let mut cur = Some(target_id.clone());
            while let Some(id) = cur {
                let Some(node) = self.nodes.get(&id) else {
                    break;
                };
                let parent = node.message.meta.parent.clone();
                ancestor_chain.push(id);
                cur = parent;
            }
            ancestor_chain.reverse();

            let mut filtered_nodes = HashMap::with_capacity(ancestor_chain.len());
            for (idx, node_id) in ancestor_chain.iter().enumerate() {
                if let Some(orig_node) = self.nodes.get(node_id) {
                    let mut cloned_node = orig_node.clone();
                    cloned_node.children.clear();
                    if let Some(next_id) = ancestor_chain.get(idx + 1) {
                        cloned_node.children.push(next_id.clone());
                    }
                    filtered_nodes.insert(node_id.clone(), cloned_node);
                }
            }
            forked.nodes = filtered_nodes;
            forked.root = ancestor_chain.first().cloned();
            forked.cursor = Some(target_id.clone());
        } else {
            forked.nodes.clear();
            forked.root = None;
            forked.cursor = None;
        }

        forked.parent_conversation_id = Some(self.conversation_id.clone());
        forked.forked_from_conversation_id = Some(self.conversation_id.clone());
        forked.set_forked_from_message_id(resolved_target);
        forked.shared_kv_prefix_tokens = shared_kv_tokens;
        forked.fork_cow_metrics = shared_kv_tokens.map(|shared| ForkCowMetrics {
            shared_prefix_tokens: shared,
            mla_page_deep_copies: 0,
            kda_state_clones: self.estimate_kda_state_clones_for_model(None, shared),
        });
        forked.title = title
            .map(|t| t.trim().to_owned())
            .filter(|t| !t.is_empty())
            .unwrap_or_else(|| format!("Fork: {}", self.title));
        forked.updated_at = current_timestamp_secs();
        Ok(forked)
    }

    /// Returns the source message ID from which this conversation was forked, if recorded (`L158.B.1`).
    #[must_use]
    pub fn forked_from_message_id(&self) -> Option<MessageId> {
        self.named_branches
            .get("__forked_from_message__")
            .and_then(|(_branch, msg_opt)| msg_opt.clone())
    }

    /// Records the source message ID from which this conversation was forked (`L158.B.1`).
    pub fn set_forked_from_message_id(&mut self, from_message_id: Option<MessageId>) {
        if let Some(msg_id) = from_message_id {
            let src_conv = self
                .forked_from_conversation_id
                .as_ref()
                .unwrap_or(&self.conversation_id);
            self.named_branches.insert(
                "__forked_from_message__".to_owned(),
                (BranchId::new(src_conv.as_str()), Some(msg_id)),
            );
        }
    }

    /// Records a forked child conversation and the message ID where the fork occurred on the parent tree (`L158.B.1`).
    pub fn record_forked_child(
        &mut self,
        child_conv_id: &ConversationId,
        from_message_id: Option<MessageId>,
    ) {
        self.named_branches.insert(
            format!("fork/{child_conv_id}"),
            (BranchId::new(child_conv_id.as_str()), from_message_id),
        );
    }

    /// Returns all `(child_conversation_id, forked_at_message_id)` pairs recorded on this parent tree (`L158.B.1`).
    #[must_use]
    pub fn forked_children(&self) -> Vec<(ConversationId, Option<MessageId>)> {
        let mut out = Vec::new();
        for (key, (branch_id, msg_opt)) in &self.named_branches {
            if key.starts_with("fork/") {
                out.push((ConversationId::new(branch_id.as_str()), msg_opt.clone()));
            }
        }
        out
    }

    /// Returns the measured [`ForkCowMetrics`] for this conversation if forked (`L158.B.1`).
    #[must_use]
    pub const fn fork_cow_metrics(&self) -> Option<ForkCowMetrics> {
        self.fork_cow_metrics
    }

    /// Sets the measured [`ForkCowMetrics`] for this conversation (`L158.B.1`).
    pub const fn set_fork_cow_metrics(&mut self, metrics: Option<ForkCowMetrics>) {
        self.fork_cow_metrics = metrics;
    }
}

/// Measured Copy-on-Write prefix sharing and state preservation metrics (`L158.B.1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize, Default)]
pub struct ForkCowMetrics {
    /// Number of parent KV prefix tokens shared without re-prefill.
    pub shared_prefix_tokens: usize,
    /// Number of MLA KV latent page buffers deep-copied (0 when shared via Arc).
    pub mla_page_deep_copies: usize,
    /// Number of KDA recurrent/conv state clones.
    pub kda_state_clones: usize,
}
