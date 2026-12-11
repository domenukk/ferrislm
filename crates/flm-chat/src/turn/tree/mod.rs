//! Conversation tree, non-destructive sibling branching, and cursor navigation.

use std::{collections::HashMap, sync::Arc};

use flm_agent::{ContentPart, Message, MessageMeta, Role};
use serde::ser::SerializeMap;

use crate::{
    error::ChatError,
    events::ChatEvent,
    model_card::ModelBinding,
    types::{BranchId, ConversationId, EventId, MessageId, PresetId, current_timestamp_secs},
};

/// Default conversation title when none has been set.
pub const DEFAULT_CONVERSATION_TITLE: &str = "New Conversation";

/// Node in the conversation tree holding message content, parent-child links, and branch affiliation.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct MessageNode {
    /// Unique message identifier.
    pub id: MessageId,
    /// Parent message identifier (`None` for root messages).
    pub parent: Option<MessageId>,
    /// Sibling children spawned from this node.
    pub children: Vec<MessageId>,
    /// Full message body.
    pub message: Message,
    /// Branch identifier this node belongs to.
    pub branch_id: BranchId,
    /// Creation timestamp (UTC seconds).
    pub created_at: u64,
    /// Attached content-addressed files.
    #[serde(default)]
    pub attachments: Vec<crate::types::AttachmentRef>,
    /// Turn execution status (Streaming, Completed, `StoppedByUser`, Failed).
    #[serde(default)]
    pub execution_status: Option<crate::types::TurnExecutionStatus>,
    /// Content-addressed pre-mutation workspace checkpoint ID (`L78.C.1`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub checkpoint_id: Option<String>,
    /// Model binding recorded when the message was generated/resolved (`L100.C.1`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model_binding: Option<ModelBinding>,
    /// Typed multimodal [`flm_tokenizer::ContentPart`] entries (`Image` / `Audio` / `Text`) resolved from `AttachmentStore` (`L102.F.1`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub resolved_content_parts: Vec<flm_tokenizer::ContentPart>,
    /// Measured execution durations of the tool calls answered in this message, in completion order.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tool_timings: Vec<crate::types::ToolCallTiming>,
}

/// Type alias for [`MessageNode`] matching the `ConversationNode` domain model (`L78.C.1`).
pub type ConversationNode = MessageNode;

impl MessageNode {
    /// Returns the typed multimodal [`flm_tokenizer::ContentPart`] entries (`Image` / `Audio` / `Text`)
    /// resolved from [`crate::attachments::AttachmentStore`] for this message node (`L102.F.1`).
    #[must_use]
    pub fn resolved_content_parts(&self) -> Vec<flm_tokenizer::ContentPart> {
        if !self.resolved_content_parts.is_empty() {
            return self.resolved_content_parts.clone();
        }
        let mut out = Vec::with_capacity(1usize.saturating_add(self.attachments.len()));
        if let Some(ContentPart::Text(first_text)) = self.message.content.first() {
            out.push(flm_tokenizer::ContentPart::Text(first_text.clone()));
        }
        for att in &self.attachments {
            out.push(crate::attachments::resolve_attachment_ref_part(att, None));
        }
        out
    }

    /// Extracts concatenated textual content from all text parts of the underlying message.
    #[must_use]
    pub fn content_text(&self) -> String {
        let mut out = String::new();
        for part in &self.message.content {
            if let ContentPart::Text(t) = part {
                out.push_str(t);
            }
        }
        out
    }

    /// Extracts concatenated reasoning content from all reasoning parts of the underlying message.
    #[must_use]
    pub fn reasoning_text(&self) -> String {
        let mut out = String::new();
        for part in &self.message.content {
            if let ContentPart::Reasoning(t) = part {
                out.push_str(t);
            }
        }
        out
    }

    /// Returns `true` if this node contains any non-empty text, reasoning, tool call/result, or attachment.
    #[must_use]
    pub fn has_visible_content(&self) -> bool {
        if !self.attachments.is_empty() {
            return true;
        }
        self.message.content.iter().any(|part| match part {
            ContentPart::Text(t) | ContentPart::Reasoning(t) => !t.trim().is_empty(),
            ContentPart::ToolCall { .. } | ContentPart::ToolResult { .. } => true,
        })
    }

    /// Returns the associated Jujutsu commit ID if recorded on this node's metadata (`L71.C.3`).
    #[must_use]
    pub fn jj_commit_id(&self) -> Option<&str> {
        self.message.meta.jj_commit_id.as_deref()
    }

    /// Returns the associated Jujutsu change ID if recorded on this node's metadata (`L71.C.3`).
    #[must_use]
    pub fn jj_change_id(&self) -> Option<&str> {
        self.message.meta.jj_change_id.as_deref()
    }

    /// Returns the associated Jujutsu operation ID if recorded on this node's metadata (`L71.C.3`).
    #[must_use]
    pub fn jj_op_id(&self) -> Option<&str> {
        self.message.meta.jj_op_id.as_deref()
    }

    /// Returns the pre-mutation workspace checkpoint ID if recorded on this node (`L78.C.1`).
    #[must_use]
    pub fn checkpoint_id(&self) -> Option<&str> {
        self.checkpoint_id
            .as_deref()
            .or(self.message.meta.checkpoint_id.as_deref())
    }

    /// Returns the immutable model binding associated with this message node (`L100.C.1`).
    #[must_use]
    pub const fn model_binding(&self) -> Option<&ModelBinding> {
        self.model_binding.as_ref()
    }

    /// Builder method attaching an immutable model binding to this message node (`L100.C.1`).
    #[must_use]
    pub fn with_model_binding(mut self, binding: ModelBinding) -> Self {
        self.model_binding = Some(binding);
        self
    }
}

/// Wrapper around `Arc<AttachmentStore>` providing pointer-based equality and skips in serialization.
#[derive(Clone)]
pub(crate) struct AttachmentStoreHandle(pub(crate) Arc<crate::attachments::AttachmentStore>);

impl std::ops::Deref for AttachmentStoreHandle {
    type Target = crate::attachments::AttachmentStore;
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl std::fmt::Debug for AttachmentStoreHandle {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("AttachmentStoreHandle")
    }
}

impl PartialEq for AttachmentStoreHandle {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }
}

fn serialize_sorted_map<K, V, S>(map: &HashMap<K, V>, serializer: S) -> Result<S::Ok, S::Error>
where
    K: serde::Serialize + AsRef<str>,
    V: serde::Serialize,
    S: serde::Serializer,
{
    let mut entries: Vec<(&K, &V)> = map.iter().collect();
    entries.sort_by(|(a, _), (b, _)| a.as_ref().cmp(b.as_ref()));
    let mut ser_map = serializer.serialize_map(Some(entries.len()))?;
    for (k, v) in entries {
        ser_map.serialize_entry(k, v)?;
    }
    ser_map.end()
}

/// Directed acyclic conversation tree providing non-destructive branching and cursor tracking.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct ConversationTree {
    /// Conversation identifier.
    pub conversation_id: ConversationId,
    /// Root node identifier (`None` if empty).
    pub root: Option<MessageId>,
    /// Active leaf node cursor.
    pub cursor: Option<MessageId>,
    /// Map of all message nodes in the tree.
    #[serde(serialize_with = "serialize_sorted_map")]
    pub nodes: HashMap<MessageId, MessageNode>,
    /// Monotonic branch generation counter.
    pub branch_counter: u32,
    /// Human-readable conversation title.
    pub title: String,
    /// Creation timestamp (UTC seconds).
    pub created_at: u64,
    /// Last update timestamp (UTC seconds).
    pub updated_at: u64,
    /// Associated preset ID.
    pub preset: PresetId,
    /// ID of the last event applied to this tree during streaming/replay.
    #[serde(default)]
    pub last_applied_event_id: Option<EventId>,
    /// Cumulative aggregate performance metrics for this conversation.
    #[serde(default)]
    pub stats: crate::stats::AggregateStats,
    /// Rich general-purpose and technical artifacts attached to this conversation.
    #[serde(default)]
    pub artifacts: crate::artifact::ArtifactStore,
    /// Optional parent `ConversationId` when opened via `/side` (`L78.A.3`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parent_conversation_id: Option<ConversationId>,
    /// Optional source `ConversationId` when cloned via `/fork` (`L78.A.3`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub forked_from_conversation_id: Option<ConversationId>,
    /// Named branches (`branch_name -> (BranchId, cursor_at_branch)`) created via `/branch [name]` (`L78.A.3`).
    #[serde(default, serialize_with = "serialize_sorted_map")]
    pub named_branches: HashMap<String, (BranchId, Option<MessageId>)>,
    /// Active branch override set when `/branch [name]` creates or switches to a named branch (`L78.A.3`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub active_branch_override: Option<BranchId>,
    /// Number of parent `RadixKvCache` prefix tokens inherited via `fork_snapshot` (`L78.A.3`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub shared_kv_prefix_tokens: Option<usize>,
    /// Measured Copy-on-Write prefix sharing and state preservation metrics (`L158.B.1`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fork_cow_metrics: Option<ForkCowMetrics>,
    /// Optional active `LoRA` adapter identity configured for this conversation (`L82.B`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub active_adapter: Option<flm_config::AdapterIdentity>,
    /// Active or resolved ensemble turns anchored on message nodes (`L112`).
    #[serde(default, serialize_with = "serialize_sorted_map")]
    pub ensemble_turns: HashMap<MessageId, crate::ensemble::EnsembleTurnGroup>,
    /// Persisted provider reasoning/signature metadata per assistant message node across steps.
    #[serde(
        default,
        skip_serializing_if = "HashMap::is_empty",
        serialize_with = "serialize_sorted_map"
    )]
    pub provider_step_metas: HashMap<MessageId, Vec<flm_agent::types::ProviderReasoningMeta>>,
    /// Persisted verbatim raw assistant text per step ordinal for multi-step KV prefix cache reuse.
    #[serde(
        default,
        skip_serializing_if = "HashMap::is_empty",
        serialize_with = "serialize_sorted_map"
    )]
    pub assistant_step_raws: HashMap<MessageId, Vec<Option<flm_agent::AssistantRaw>>>,
    /// Persisted sticky thinking mode resolution across turns and restarts (`L153.A.1`).
    #[cfg(not(target_arch = "wasm32"))]
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thinking_resolution: Option<crate::turn_prompt::ThinkingResolution>,
    /// Persisted stable conversation tool set across turns and restarts (`L153.A.2`).
    #[cfg(not(target_arch = "wasm32"))]
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub conversation_tool_set: Option<crate::turn_prompt::tool_set::ConversationToolSet>,
    /// Optional attached content-addressed attachment store for loading real bytes (`L105.B.1`).
    #[serde(skip)]
    pub(crate) attachment_store: Option<AttachmentStoreHandle>,
}

impl ConversationTree {
    /// Creates a new empty conversation tree.
    #[must_use]
    pub fn new(conversation_id: ConversationId, preset: PresetId) -> Self {
        let now = current_timestamp_secs();
        Self {
            conversation_id,
            root: None,
            cursor: None,
            nodes: HashMap::new(),
            branch_counter: 0,
            title: DEFAULT_CONVERSATION_TITLE.to_owned(),
            created_at: now,
            updated_at: now,
            preset,
            last_applied_event_id: None,
            stats: crate::stats::AggregateStats::default(),
            artifacts: crate::artifact::ArtifactStore::default(),
            parent_conversation_id: None,
            forked_from_conversation_id: None,
            named_branches: HashMap::new(),
            active_branch_override: None,
            shared_kv_prefix_tokens: None,
            fork_cow_metrics: None,
            active_adapter: None,
            ensemble_turns: HashMap::new(),
            provider_step_metas: HashMap::new(),
            assistant_step_raws: HashMap::new(),
            #[cfg(not(target_arch = "wasm32"))]
            thinking_resolution: None,
            #[cfg(not(target_arch = "wasm32"))]
            conversation_tool_set: None,
            attachment_store: None,
        }
    }

    /// Binds an [`crate::attachments::AttachmentStore`] to this conversation tree for resolving real attachment payloads (`L105.B.1`).
    pub fn set_attachment_store(&mut self, store: Arc<crate::attachments::AttachmentStore>) {
        self.attachment_store = Some(AttachmentStoreHandle(store));
    }

    /// Records signed/redacted provider reasoning metadata for `step_ordinal` of assistant message `msg_id`.
    pub fn record_provider_step_meta(
        &mut self,
        msg_id: &MessageId,
        step_ordinal: usize,
        meta: flm_agent::types::ProviderReasoningMeta,
    ) {
        if meta.is_empty() {
            return;
        }
        let entries = self.provider_step_metas.entry(msg_id.clone()).or_default();
        if entries.len() <= step_ordinal {
            entries.resize_with(step_ordinal.saturating_add(1), Default::default);
        }
        if let Some(slot) = entries.get_mut(step_ordinal) {
            *slot = meta;
        }
    }

    /// Returns the persisted provider reasoning metadata per step ordinal for `msg_id`, if any.
    #[must_use]
    pub fn provider_step_metas_for(
        &self,
        msg_id: &MessageId,
    ) -> Option<&[flm_agent::types::ProviderReasoningMeta]> {
        self.provider_step_metas.get(msg_id).map(Vec::as_slice)
    }

    /// Records exact verbatim raw assistant output for `step_ordinal` of assistant message `msg_id`.
    pub fn record_assistant_step_raw(
        &mut self,
        msg_id: &MessageId,
        step_ordinal: usize,
        raw: flm_agent::AssistantRaw,
    ) {
        if raw.text.is_empty() {
            return;
        }
        let entries = self.assistant_step_raws.entry(msg_id.clone()).or_default();
        if entries.len() <= step_ordinal {
            entries.resize_with(step_ordinal.saturating_add(1), || None);
        }
        if let Some(slot) = entries.get_mut(step_ordinal) {
            *slot = Some(raw);
        }
    }

    /// Returns the persisted verbatim raw assistant outputs per step ordinal for `msg_id`, if any.
    #[must_use]
    pub fn assistant_step_raws_for(
        &self,
        msg_id: &MessageId,
    ) -> Option<&[Option<flm_agent::AssistantRaw>]> {
        self.assistant_step_raws.get(msg_id).map(Vec::as_slice)
    }

    /// Returns the active adapter identity for this conversation, if configured (`L82.B`).
    #[must_use]
    pub const fn active_adapter(&self) -> Option<&flm_config::AdapterIdentity> {
        self.active_adapter.as_ref()
    }

    /// Sets or clears the active adapter identity for this conversation (`L82.B`).
    pub fn set_active_adapter(&mut self, adapter: Option<flm_config::AdapterIdentity>) {
        self.active_adapter = adapter;
        self.updated_at = current_timestamp_secs();
    }

    /// Returns the persisted sticky thinking mode resolution for this conversation, if any (`L153.A.1`).
    #[cfg(not(target_arch = "wasm32"))]
    #[must_use]
    pub const fn thinking_resolution(&self) -> Option<crate::turn_prompt::ThinkingResolution> {
        self.thinking_resolution
    }

    /// Sets or updates the persisted sticky thinking mode resolution for this conversation (`L153.A.1`).
    #[cfg(not(target_arch = "wasm32"))]
    pub fn set_thinking_resolution(
        &mut self,
        resolution: Option<crate::turn_prompt::ThinkingResolution>,
    ) {
        self.thinking_resolution = resolution;
        self.updated_at = current_timestamp_secs();
    }

    /// Returns the persisted stable conversation tool set for this conversation, if any (`L153.A.2`).
    #[cfg(not(target_arch = "wasm32"))]
    #[must_use]
    pub const fn conversation_tool_set(
        &self,
    ) -> Option<&crate::turn_prompt::tool_set::ConversationToolSet> {
        self.conversation_tool_set.as_ref()
    }

    /// Sets or updates the persisted stable conversation tool set for this conversation (`L153.A.2`).
    #[cfg(not(target_arch = "wasm32"))]
    pub fn set_conversation_tool_set(
        &mut self,
        tool_set: Option<crate::turn_prompt::tool_set::ConversationToolSet>,
    ) {
        self.conversation_tool_set = tool_set;
        self.updated_at = current_timestamp_secs();
    }

    /// Allocates a new distinct branch identifier.
    pub fn next_branch_id(&mut self) -> BranchId {
        self.branch_counter = self.branch_counter.saturating_add(1);
        BranchId::new(format!("b_{}", self.branch_counter))
    }

    fn resolve_branch_id_for_parent(
        &mut self,
        parent: Option<&MessageId>,
    ) -> Result<BranchId, ChatError> {
        if let Some(ref override_branch) = self.active_branch_override {
            if let Some(parent_id) = parent
                && !self.nodes.contains_key(parent_id)
            {
                return Err(ChatError::NodeNotFound {
                    id: (*parent_id).clone(),
                });
            }
            return Ok(override_branch.clone());
        }
        if let Some(parent_id) = parent {
            let parent_node = self
                .nodes
                .get(parent_id)
                .ok_or_else(|| ChatError::NodeNotFound {
                    id: (*parent_id).clone(),
                })?;
            Ok(parent_node.branch_id.clone())
        } else {
            Ok(self.next_branch_id())
        }
    }

    pub(crate) fn link_and_insert_node(
        &mut self,
        node: MessageNode,
        now: u64,
    ) -> Result<MessageId, ChatError> {
        let message_id = node.id.clone();
        if let Some(parent_id) = &node.parent {
            let parent_node =
                self.nodes
                    .get_mut(parent_id)
                    .ok_or_else(|| ChatError::NodeNotFound {
                        id: parent_id.clone(),
                    })?;
            parent_node.children.push(message_id.clone());
        } else {
            self.root = Some(message_id.clone());
        }

        let inserted = self.nodes.insert(message_id.clone(), node);
        debug_assert!(inserted.is_none());
        self.cursor = Some(message_id.clone());
        self.updated_at = now;

        Ok(message_id)
    }

    /// Appends a user message to the active cursor, resolving attachments from an optional [`crate::attachments::AttachmentStore`] (`L105.B.1`).
    ///
    /// # Errors
    /// Returns [`ChatError`] if the parent cursor cannot be found.
    pub fn append_user_message_with_store(
        &mut self,
        text: String,
        attachments: Vec<crate::types::AttachmentRef>,
        store: Option<&crate::attachments::AttachmentStore>,
    ) -> Result<MessageId, ChatError> {
        let local_store = if store.is_none() {
            self.attachment_store.clone()
        } else {
            None
        };
        let store_ref = store.or(local_store.as_deref());
        let now = current_timestamp_secs();
        let message_id = MessageId::new(uuid::Uuid::new_v4().to_string());
        let parent = self.cursor.clone();
        let branch_id = self.resolve_branch_id_for_parent(parent.as_ref())?;

        let is_default_title =
            self.title == DEFAULT_CONVERSATION_TITLE || self.title.trim().is_empty();
        let prompt_title = if is_default_title && !text.trim().is_empty() {
            Some(text.trim().to_owned())
        } else {
            None
        };

        let mut content = vec![ContentPart::Text(text.clone())];
        let mut resolved_content_parts = vec![flm_tokenizer::ContentPart::Text(text)];
        for att in &attachments {
            let resolved_part = crate::attachments::resolve_attachment_ref_part(att, store_ref);
            let desc = match &resolved_part {
                flm_tokenizer::ContentPart::Image(media) => {
                    format!(
                        "[Image: {} ({}, sha256={})]",
                        att.name,
                        att.mime_type,
                        media.to_hex()
                    )
                }
                flm_tokenizer::ContentPart::Audio(media) => {
                    format!(
                        "[Audio: {} ({}, sha256={})]",
                        att.name,
                        att.mime_type,
                        media.to_hex()
                    )
                }
                flm_tokenizer::ContentPart::Video(media) => {
                    format!(
                        "[Video: {} ({}, sha256={})]",
                        att.name,
                        att.mime_type,
                        media.to_hex()
                    )
                }
                flm_tokenizer::ContentPart::Text(body) => {
                    format!(
                        "<attachment name=\"{}\" mime=\"{}\">\n{}\n</attachment>",
                        att.name, att.mime_type, body
                    )
                }
            };
            content.push(ContentPart::Text(desc));
            resolved_content_parts.push(resolved_part);
        }

        let message = Message {
            id: message_id.clone(),
            role: Role::User,
            content,
            meta: MessageMeta {
                token_count: None,
                model: None,
                created_at: Some(now),
                stats: None,
                parent: parent.clone(),
                ..Default::default()
            },
        };

        let node = MessageNode {
            id: message_id,
            parent,
            children: Vec::new(),
            message,
            branch_id,
            created_at: now,
            attachments,
            execution_status: None,
            checkpoint_id: None,
            model_binding: None,
            resolved_content_parts,
            tool_timings: Vec::new(),
        };

        let res = self.link_and_insert_node(node, now);
        if res.is_ok()
            && let Some(t) = prompt_title
        {
            self.title = t;
        }
        res
    }

    /// Appends a user message to the active cursor.
    /// # Errors
    /// Returns [`ChatError`] if the parent cursor cannot be found.
    pub fn append_user_message(
        &mut self,
        text: String,
        attachments: Vec<crate::types::AttachmentRef>,
    ) -> Result<MessageId, ChatError> {
        self.append_user_message_with_store(text, attachments, None)
    }

    /// Appends an assistant placeholder node to the active cursor.
    /// # Errors
    /// Returns [`ChatError`] if the parent cursor cannot be found.
    pub fn append_assistant_placeholder(
        &mut self,
        model: Option<String>,
    ) -> Result<MessageId, ChatError> {
        let now = current_timestamp_secs();
        let message_id = MessageId::new(uuid::Uuid::new_v4().to_string());
        let parent = self.cursor.clone();
        let branch_id = self.resolve_branch_id_for_parent(parent.as_ref())?;

        let message = Message {
            id: message_id.clone(),
            role: Role::Assistant,
            content: Vec::new(),
            meta: MessageMeta {
                token_count: None,
                model,
                created_at: Some(now),
                stats: None,
                parent: parent.clone(),
                ..Default::default()
            },
        };

        let node = MessageNode {
            id: message_id,
            parent,
            children: Vec::new(),
            message,
            branch_id,
            created_at: now,
            attachments: Vec::new(),
            resolved_content_parts: Vec::new(),
            tool_timings: Vec::new(),
            execution_status: Some(crate::types::TurnExecutionStatus::Streaming),
            checkpoint_id: None,
            model_binding: None,
        };

        self.link_and_insert_node(node, now)
    }

    /// Appends an assistant placeholder node with an explicit [`ModelBinding`] (`L100.C.1`).
    /// # Errors
    /// Returns [`ChatError`] if the parent cursor cannot be found.
    pub fn append_assistant_placeholder_with_binding(
        &mut self,
        binding: ModelBinding,
    ) -> Result<MessageId, ChatError> {
        let now = current_timestamp_secs();
        let message_id = MessageId::new(uuid::Uuid::new_v4().to_string());
        let parent = self.cursor.clone();
        let branch_id = self.resolve_branch_id_for_parent(parent.as_ref())?;

        let message = Message {
            id: message_id.clone(),
            role: Role::Assistant,
            content: Vec::new(),
            meta: MessageMeta {
                token_count: None,
                model: Some(binding.model_id.clone()),
                created_at: Some(now),
                stats: None,
                parent: parent.clone(),
                ..Default::default()
            },
        };

        let node = MessageNode {
            id: message_id,
            parent,
            children: Vec::new(),
            message,
            branch_id,
            created_at: now,
            attachments: Vec::new(),
            resolved_content_parts: Vec::new(),
            tool_timings: Vec::new(),
            execution_status: Some(crate::types::TurnExecutionStatus::Streaming),
            checkpoint_id: None,
            model_binding: Some(binding),
        };

        self.link_and_insert_node(node, now)
    }

    /// Appends a finalized assistant message with immediate text and an explicit [`ModelBinding`] (`L100.C.1`).
    /// # Errors
    /// Returns [`ChatError`] if the parent cursor cannot be found.
    pub fn append_assistant_message_with_binding(
        &mut self,
        text: String,
        binding: ModelBinding,
    ) -> Result<MessageId, ChatError> {
        let node_id = self.append_assistant_placeholder_with_binding(binding)?;
        let delta_ev = ChatEvent::Delta { text };
        self.apply_event_to_active_message(&delta_ev)?;
        Ok(node_id)
    }

    /// Appends a tool observation result message inheriting its calling assistant's [`ModelBinding`] (`L100.C.1`).
    /// # Errors
    /// Returns [`ChatError`] if the parent cursor cannot be found.
    pub fn append_tool_result_message(&mut self, output: String) -> Result<MessageId, ChatError> {
        let now = current_timestamp_secs();
        let message_id = MessageId::new(uuid::Uuid::new_v4().to_string());
        let parent = self.cursor.clone();
        let branch_id = self.resolve_branch_id_for_parent(parent.as_ref())?;

        let inherited_binding = parent
            .as_ref()
            .and_then(|pid| self.nodes.get(pid))
            .and_then(|pnode| pnode.model_binding.as_ref())
            .map(|b| b.inherit_for_tool_result(now.saturating_mul(1000)));

        let message = Message {
            id: message_id.clone(),
            role: Role::Tool,
            content: vec![ContentPart::ToolResult {
                id: flm_agent::ToolCallId::new("call_inherited"),
                output,
                is_error: false,
            }],
            meta: MessageMeta {
                token_count: None,
                model: inherited_binding.as_ref().map(|b| b.model_id.clone()),
                created_at: Some(now),
                stats: None,
                parent: parent.clone(),
                ..Default::default()
            },
        };

        let node = MessageNode {
            id: message_id,
            parent,
            children: Vec::new(),
            message,
            branch_id,
            created_at: now,
            attachments: Vec::new(),
            resolved_content_parts: Vec::new(),
            tool_timings: Vec::new(),
            execution_status: Some(crate::types::TurnExecutionStatus::Completed),
            checkpoint_id: None,
            model_binding: inherited_binding,
        };

        self.link_and_insert_node(node, now)
    }

    /// Returns the derived current model binding along the active cursor path (`L100.C.1`).
    #[must_use]
    pub fn current_model_binding(&self) -> Option<&ModelBinding> {
        let mut curr = self.cursor.as_ref();
        while let Some(node_id) = curr {
            if let Some(node) = self.nodes.get(node_id) {
                if let Some(ref binding) = node.model_binding {
                    return Some(binding);
                }
                curr = node.parent.as_ref();
            } else {
                break;
            }
        }
        None
    }

    /// Regenerates a target message under a different [`ModelBinding`] by forking a sibling [`BranchId`] (`L100.C.2`).
    ///
    /// Preserves prefix-cache hits and historical [`ModelBinding`] immutability on the original branch.
    /// # Errors
    /// Returns [`ChatError::NodeNotFound`] if `target_msg_id` is missing.
    pub fn regenerate_with_model_fork(
        &mut self,
        target_msg_id: &MessageId,
        new_binding: ModelBinding,
        regenerated_content: String,
    ) -> Result<(BranchId, MessageId), ChatError> {
        let target_node = self
            .nodes
            .get(target_msg_id)
            .ok_or_else(|| ChatError::NodeNotFound {
                id: (*target_msg_id).clone(),
            })?;
        let original_branch = target_node.branch_id.clone();
        let parent_id = target_node.parent.clone();

        let sanitized_model: String = new_binding
            .model_id
            .chars()
            .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
            .collect();
        let new_branch = BranchId::new(format!(
            "{}_regen_{sanitized_model}",
            original_branch.as_str()
        ));

        let now = current_timestamp_secs();
        let new_msg_id = MessageId::new(format!("{}_fork", target_msg_id.as_str()));

        let message = Message {
            id: new_msg_id.clone(),
            role: target_node.message.role,
            content: vec![ContentPart::Text(regenerated_content)],
            meta: MessageMeta {
                token_count: None,
                model: Some(new_binding.model_id.clone()),
                created_at: Some(now),
                stats: None,
                parent: parent_id.clone(),
                ..Default::default()
            },
        };

        let new_node = MessageNode {
            id: new_msg_id.clone(),
            parent: parent_id.clone(),
            children: Vec::new(),
            message,
            branch_id: new_branch.clone(),
            created_at: now,
            attachments: Vec::new(),
            resolved_content_parts: Vec::new(),
            tool_timings: Vec::new(),
            execution_status: Some(crate::types::TurnExecutionStatus::Completed),
            checkpoint_id: None,
            model_binding: Some(new_binding),
        };

        if let Some(ref pid) = parent_id
            && let Some(parent_node) = self.nodes.get_mut(pid)
        {
            parent_node.children.push(new_msg_id.clone());
        }
        self.nodes.insert(new_msg_id.clone(), new_node);
        self.cursor = Some(new_msg_id.clone());
        self.updated_at = now;

        Ok((new_branch, new_msg_id))
    }

    /// Appends a finalized assistant message with immediate text content to the active cursor.
    /// # Errors
    /// Returns [`ChatError`] if the parent cursor cannot be found.
    pub fn append_assistant_message(&mut self, text: String) -> Result<MessageId, ChatError> {
        let node_id = self.append_assistant_placeholder(None)?;
        let delta_ev = ChatEvent::Delta { text };
        self.apply_event_to_active_message(&delta_ev)?;
        Ok(node_id)
    }

    /// Updates the active assistant message node at the cursor with incoming chat events.
    /// # Errors
    /// Returns [`ChatError`] if the cursor is missing or invalid.
    pub fn apply_event_to_active_message(&mut self, event: &ChatEvent) -> Result<(), ChatError> {
        if let ChatEvent::TurnStarted { message, .. } = event {
            self.handle_turn_started(message);
            return Ok(());
        }

        if let ChatEvent::Resumed { message, .. } = event {
            self.cursor = Some(message.clone());
            if let Some(node) = self.nodes.get_mut(message) {
                node.execution_status = Some(crate::types::TurnExecutionStatus::Streaming);
            }
            self.updated_at = current_timestamp_secs();
            return Ok(());
        }

        if let ChatEvent::Done { usage, stats, .. } = event {
            self.stats.record_turn(stats, usage);
        }

        let cursor_id = self
            .cursor
            .as_ref()
            .ok_or_else(|| ChatError::Internal {
                details: "cannot apply event to empty tree cursor".to_owned(),
            })?
            .clone();

        let node = self
            .nodes
            .get_mut(&cursor_id)
            .ok_or_else(|| ChatError::NodeNotFound {
                id: cursor_id.clone(),
            })?;

        Self::apply_event_payload(node, event, &mut self.title);
        self.updated_at = current_timestamp_secs();
        Ok(())
    }

    fn handle_turn_started(&mut self, message: &MessageId) {
        if !self.nodes.contains_key(message) {
            let now = current_timestamp_secs();
            let branch_id = self.next_branch_id();
            let node = MessageNode {
                id: message.clone(),
                parent: self.cursor.clone(),
                children: Vec::new(),
                message: Message {
                    id: message.clone(),
                    role: Role::Assistant,
                    content: Vec::new(),
                    meta: MessageMeta {
                        token_count: None,
                        model: None,
                        created_at: Some(now),
                        stats: None,
                        parent: self.cursor.clone(),
                        ..Default::default()
                    },
                },
                branch_id,
                created_at: now,
                attachments: Vec::new(),
                resolved_content_parts: Vec::new(),
                tool_timings: Vec::new(),
                execution_status: Some(crate::types::TurnExecutionStatus::Streaming),
                checkpoint_id: None,
                model_binding: None,
            };
            if let Some(parent_id) = &self.cursor {
                if let Some(p) = self.nodes.get_mut(parent_id) {
                    p.children.push(message.clone());
                }
            } else {
                self.root = Some(message.clone());
            }
            self.nodes.insert(message.clone(), node);
        }
        self.cursor = Some(message.clone());
        self.updated_at = current_timestamp_secs();
    }

    fn apply_event_payload(node: &mut MessageNode, event: &ChatEvent, title: &mut String) {
        match event {
            ChatEvent::Delta { text } | ChatEvent::AssistantDelta { text, .. } => {
                Self::append_text_delta(node, text);
            }
            ChatEvent::Reasoning { text } | ChatEvent::ThinkingDelta { text, .. } => {
                Self::append_reasoning_delta(node, text);
            }
            ChatEvent::ToolCall {
                id,
                name,
                args_delta,
            } => Self::append_tool_call_delta(node, id, name, args_delta),
            ChatEvent::ToolResult {
                id,
                ok,
                preview,
                duration,
            } => {
                node.message.content.push(ContentPart::ToolResult {
                    id: id.clone(),
                    output: preview.clone(),
                    is_error: !*ok,
                });
                Self::record_tool_timing(node, id, *duration);
            }
            ChatEvent::Title { text } => title.clone_from(text),
            ChatEvent::Done {
                reason,
                usage,
                stats,
            } => {
                node.execution_status = Some(if *reason == crate::types::FinishReason::Cancelled {
                    crate::types::TurnExecutionStatus::StoppedByUser
                } else {
                    crate::types::TurnExecutionStatus::Completed
                });
                node.message.meta.token_count =
                    Some(crate::types::TokenCount::new(usage.completion_tokens));
                node.message.meta.stats = match serde_json::to_string(stats) {
                    Ok(s) => Some(s),
                    Err(err) => {
                        tracing::warn!("failed serializing turn stats to JSON: {err}");
                        Some("{}".to_owned())
                    }
                };
            }
            ChatEvent::TurnCommitted { .. }
                if node.execution_status == Some(crate::types::TurnExecutionStatus::Streaming) =>
            {
                node.execution_status = Some(crate::types::TurnExecutionStatus::Completed);
            }
            ChatEvent::Error(err) => {
                node.execution_status = Some(crate::types::TurnExecutionStatus::Failed);
                if !node.has_visible_content() {
                    Self::append_text_delta(node, &err.to_string());
                }
            }
            _ => {}
        }
    }

    fn append_text_delta(node: &mut MessageNode, text: &str) {
        if let Some(ContentPart::Text(existing)) = node.message.content.last_mut() {
            existing.push_str(text);
        } else {
            node.message
                .content
                .push(ContentPart::Text(text.to_owned()));
        }
    }

    fn record_tool_timing(
        node: &mut MessageNode,
        id: &crate::types::ToolCallId,
        duration: std::time::Duration,
    ) {
        let timing = crate::types::ToolCallTiming::from_duration(id.clone(), duration);
        match node.tool_timings.iter_mut().find(|t| &t.id == id) {
            Some(existing) => *existing = timing,
            None => node.tool_timings.push(timing),
        }
    }

    fn append_reasoning_delta(node: &mut MessageNode, text: &str) {
        if let Some(ContentPart::Reasoning(existing)) = node.message.content.last_mut() {
            existing.push_str(text);
        } else {
            node.message
                .content
                .push(ContentPart::Reasoning(text.to_owned()));
        }
    }

    /// Captures and stores verbatim assistant raw text and token count on the active message node (`Track L153.A.3`).
    pub fn capture_assistant_raw(&mut self, text: String, token_count: usize) {
        if let Some(cursor_id) = &self.cursor
            && let Some(node) = self.nodes.get_mut(cursor_id)
            && node.message.role == Role::Assistant
        {
            node.message.meta.assistant_raw = Some(flm_agent::AssistantRaw::new(text, token_count));
        }
    }
}

mod tree_tail;
pub use tree_tail::ForkCowMetrics;
