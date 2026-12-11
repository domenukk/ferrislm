#![forbid(unsafe_code)]
//! Conversation management and pagination API entrypoints.

use flm_chat::{
    BranchId, ChatError, ConversationId, ConversationSearchResult, ConversationSummary, MessageId,
    Page, PresetId, TrajectoryMessage, TrajectoryPage, build_trajectory_page,
    find_trajectory_message,
};

use crate::state::{get_app, run_boundary_async};

/// Retrieves a paged list of conversation summaries from the store, synchronized with the
/// Rust-owned [`flm_chat::ConversationOverviewIndex`] and sorted by `cmp_overview_order` (`L95.A.1`).
///
/// # Errors
/// Returns [`ChatError`] if storage index reading encounters an error.
pub async fn list_conversations(page: Page) -> Result<Vec<ConversationSummary>, ChatError> {
    run_boundary_async(|| async move {
        let app = get_app()?;
        let sorted = app.sync_overview_from_store().await?;
        let total = sorted.len();
        if page.offset >= total {
            Ok(Vec::new())
        } else {
            let end = (page.offset.saturating_add(page.limit)).min(total);
            Ok(sorted
                .get(page.offset..end)
                .map_or_else(Vec::new, <[ConversationSummary]>::to_vec))
        }
    })
    .await
}

/// Creates a new conversation initialized with the given preset identifier string.
///
/// # Errors
/// Returns [`ChatError`] if preset is invalid or creation fails.
pub async fn create_conversation(preset: String) -> Result<String, ChatError> {
    run_boundary_async(|| async move {
        let app = get_app()?;
        let preset_id = if preset.trim().is_empty() {
            PresetId::assistant()
        } else {
            PresetId::try_from(preset.as_str())?
        };
        let conv_id = app.create(preset_id).await?;
        Ok(conv_id.0)
    })
    .await
}

/// Retrieves metadata summary for a specific conversation by ID.
///
/// # Errors
/// Returns [`ChatError`] if conversation is not found or fails to load.
pub async fn get_conversation(id: String) -> Result<ConversationSummary, ChatError> {
    run_boundary_async(|| async move {
        let app = get_app()?;
        let conv_id = ConversationId::try_from(id.as_str())?;
        let tree = app.get_conversation(&conv_id).await?;
        Ok(tree.summary())
    })
    .await
}

/// Deletes a conversation by ID, releasing associated stored data.
///
/// # Errors
/// Returns [`ChatError`] if conversation deletion fails.
pub async fn delete_conversation(id: String) -> Result<(), ChatError> {
    run_boundary_async(|| async move {
        let app = get_app()?;
        let conv_id = ConversationId::try_from(id.as_str())?;
        app.delete_conversation(&conv_id).await
    })
    .await
}

/// Switches active branch for a conversation.
///
/// # Errors
/// Returns [`ChatError`] if IDs are malformed or conversation does not exist.
pub async fn set_branch(conv: String, branch: String) -> Result<(), ChatError> {
    run_boundary_async(|| async move {
        let conv_id = ConversationId::try_from(conv.as_str())?;
        let branch_id = BranchId::try_from(branch.as_str())?;
        let app = get_app()?;
        app.switch_branch(&conv_id, &branch_id).await
    })
    .await
}

/// Searches all conversations and message nodes using full-text index.
///
/// # Errors
/// Returns [`ChatError`] if search execution fails.
pub async fn search_conversations(
    query: String,
    limit: usize,
) -> Result<Vec<ConversationSearchResult>, ChatError> {
    run_boundary_async(|| async move {
        let app = get_app()?;
        app.search(&query, limit).await
    })
    .await
}

/// Loads a paginated slice of the persisted active-branch trajectory for `conv`.
///
/// `before_index` selects the exclusive end of the slice (defaults to the trajectory tail);
/// `limit` bounds the number of messages returned. Bulky tool outputs and reasoning chains
/// are truncated per [`flm_chat::MAX_INLINE_UI_PAYLOAD_BYTES`]; use
/// [`load_message_full_payload`] to recall the untruncated message on demand.
///
/// # Errors
/// Returns [`ChatError`] if the ID is malformed, the conversation is missing, or a
/// persisted node cannot be decoded.
pub async fn load_messages_page(
    conv: String,
    before_index: Option<usize>,
    limit: usize,
) -> Result<TrajectoryPage, ChatError> {
    run_boundary_async(|| async move {
        let conv_id = ConversationId::try_from(conv.as_str())?;
        let app = get_app()?;
        let tree = app.get_conversation(&conv_id).await?;
        build_trajectory_page(&tree, before_index, limit)
    })
    .await
}

/// Loads the full untruncated payload of message `msg` on the active branch of `conv`.
///
/// Returns `None` if no message with that ID exists on the active branch.
///
/// # Errors
/// Returns [`ChatError`] if the IDs are malformed or the conversation cannot be loaded.
pub async fn load_message_full_payload(
    conv: String,
    msg: String,
) -> Result<Option<TrajectoryMessage>, ChatError> {
    run_boundary_async(|| async move {
        let conv_id = ConversationId::try_from(conv.as_str())?;
        let msg_id = MessageId::try_from(msg.as_str())?;
        let app = get_app()?;
        let tree = app.get_conversation(&conv_id).await?;
        find_trajectory_message(&tree, &msg_id)
    })
    .await
}

/// Responds to a pending `ask_question` or decision gate on `conv` (`L95.B.1`).
///
/// # Errors
/// Returns [`ChatError`] if `conv` is invalid or no matching question is pending.
pub async fn respond_to_question(
    conv: String,
    question_id: Option<String>,
    answer_text: String,
) -> Result<ConversationSummary, ChatError> {
    run_boundary_async(|| async move {
        let conv_id = ConversationId::try_from(conv.as_str())?;
        let app = get_app()?;
        app.respond_to_question(&conv_id, question_id.as_deref(), &answer_text)
            .await
    })
    .await
}

/// Marks `conv` as read (`unread_turn_count = 0`, `last_read_at_ms = now_ms`, `L95.C.1`).
///
/// # Errors
/// Returns [`ChatError`] if `conv` is invalid or missing.
pub async fn mark_conversation_read(conv: String) -> Result<ConversationSummary, ChatError> {
    run_boundary_async(|| async move {
        let conv_id = ConversationId::try_from(conv.as_str())?;
        let app = get_app()?;
        app.mark_conversation_read(&conv_id).await
    })
    .await
}

/// Pins or unpins `conv` in the conversation overview (`L95.A.1`).
///
/// # Errors
/// Returns [`ChatError`] if `conv` is invalid or missing.
#[flutter_rust_bridge::frb(ignore)]
pub async fn set_conversation_pinned(
    conv: String,
    pinned: bool,
) -> Result<ConversationSummary, ChatError> {
    run_boundary_async(|| async move {
        let conv_id = ConversationId::try_from(conv.as_str())?;
        let app = get_app()?;
        let pinned_summary = app.set_conversation_pinned(&conv_id, pinned).await?;
        Ok(pinned_summary)
    })
    .await
}

/// Archives or unarchives `conv` in the conversation overview (`L95.A.1`).
///
/// # Errors
/// Returns [`ChatError`] if `conv` is invalid or missing.
#[flutter_rust_bridge::frb(ignore)]
pub async fn set_conversation_archived(
    conv: String,
    archived: bool,
) -> Result<ConversationSummary, ChatError> {
    run_boundary_async(|| async move {
        let conv_id = ConversationId::try_from(conv.as_str())?;
        let app = get_app()?;
        let archived_summary = app.set_conversation_archived(&conv_id, archived).await?;
        Ok(archived_summary)
    })
    .await
}

/// Marks `conv` as read at an optional message ID (`L95.C.1`).
///
/// # Errors
/// Returns [`ChatError`] if `conv` is invalid or missing.
#[flutter_rust_bridge::frb(ignore)]
pub async fn mark_conversation_read_at(
    conv: String,
    message_id: Option<String>,
) -> Result<ConversationSummary, ChatError> {
    run_boundary_async(|| async move {
        let conv_id = ConversationId::try_from(conv.as_str())?;
        let msg_id = message_id.as_deref().map(MessageId::try_from).transpose()?;
        let app = get_app()?;
        let read_summary = app.mark_conversation_read_at(&conv_id, msg_id).await?;
        Ok(read_summary)
    })
    .await
}

/// Marks `conv` as unread (`unread_turn_count >= 1`, `CompletedUnread`) (`L95.C.1`).
///
/// # Errors
/// Returns [`ChatError`] if `conv` is invalid or missing.
#[flutter_rust_bridge::frb(ignore)]
pub async fn mark_conversation_unread(conv: String) -> Result<ConversationSummary, ChatError> {
    run_boundary_async(|| async move {
        let conv_id = ConversationId::try_from(conv.as_str())?;
        let app = get_app()?;
        let unread_summary = app.mark_conversation_unread(&conv_id).await?;
        Ok(unread_summary)
    })
    .await
}

/// Exports a self-contained `flm-handoff://v1/<base64url>` handoff capsule URI for `conv` (`L95.F.2`).
///
/// # Errors
/// Returns [`ChatError`] if `conv` is invalid or cannot be exported.
#[flutter_rust_bridge::frb(ignore)]
pub async fn export_conversation_handoff(conv: String) -> Result<String, ChatError> {
    run_boundary_async(|| async move {
        let conv_id = ConversationId::try_from(conv.as_str())?;
        let app = get_app()?;
        let handoff = app.export_conversation_handoff(&conv_id).await?;
        Ok(handoff)
    })
    .await
}

/// Imports (or CRDT-merges) a `flm-handoff://v1/<base64url>` handoff capsule URI (`L95.F.2`).
///
/// # Errors
/// Returns [`ChatError`] if the capsule is invalid or fails SHA-256 verification.
#[flutter_rust_bridge::frb(ignore)]
pub async fn import_conversation_handoff(
    handoff_uri: String,
) -> Result<ConversationSummary, ChatError> {
    run_boundary_async(|| async move {
        let app = get_app()?;
        let capsule = app.import_conversation_handoff(&handoff_uri).await?;
        Ok(capsule.summary)
    })
    .await
}

/// Forks a conversation at an optional message ID and title (`L158.B.1`).
///
/// # Errors
/// Returns [`ChatError`] if conversation lookup or forking fails.
pub async fn fork_conversation(
    conv_id: String,
    from_message_id: Option<String>,
    title: Option<String>,
) -> Result<ConversationSummary, ChatError> {
    run_boundary_async(|| async move {
        let app = get_app()?;
        let source_id = ConversationId::try_from(conv_id.as_str())?;
        let msg_id = from_message_id
            .as_deref()
            .map(MessageId::try_from)
            .transpose()?;
        let forked_tree = app.fork_conversation(&source_id, msg_id, title).await?;
        Ok(forked_tree.summary())
    })
    .await
}

/// JSON-serialized conversation pinning and handoff RPC request tunneled over FFI (`L139.A.5`).
#[flutter_rust_bridge::frb(ignore)]
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum ConversationRpcRequest {
    /// Fork a conversation from a specific message ID with optional title (`L158.B.1`).
    #[serde(alias = "fork")]
    ForkConversation {
        /// Source conversation ID.
        #[serde(alias = "id")]
        conv: String,
        /// Optional message ID to fork from.
        #[serde(default)]
        from_message_id: Option<String>,
        /// Optional new conversation title.
        #[serde(default)]
        title: Option<String>,
    },
    /// Pin or unpin a conversation (`L95.A.1`).
    #[serde(alias = "set_pinned")]
    SetConversationPinned {
        /// Conversation ID.
        #[serde(alias = "id")]
        conv: String,
        /// Desired pinned state.
        pinned: bool,
    },
    /// Rename a conversation (`L95.A.1`).
    #[serde(alias = "rename")]
    RenameConversation {
        /// Conversation ID.
        #[serde(alias = "id")]
        conv: String,
        /// Updated conversation title.
        title: String,
    },
    /// Archive or unarchive a conversation (`L95.A.1`).
    #[serde(alias = "set_archived")]
    SetConversationArchived {
        /// Conversation ID.
        #[serde(alias = "id")]
        conv: String,
        /// Desired archived state.
        archived: bool,
    },
    /// Mark conversation as read at optional message ID (`L95.C.1`).
    #[serde(alias = "mark_read")]
    MarkConversationReadAt {
        /// Conversation ID.
        #[serde(alias = "id")]
        conv: String,
        /// Optional message ID read up to.
        #[serde(default)]
        message_id: Option<String>,
    },
    /// Mark conversation as unread (`L95.C.1`).
    #[serde(alias = "mark_unread")]
    MarkConversationUnread {
        /// Conversation ID.
        #[serde(alias = "id")]
        conv: String,
    },
    /// Retrieve comprehensive metrics, tokens, perf, and subagent info for a conversation.
    #[serde(alias = "get_details")]
    GetConversationDetails {
        /// Conversation ID.
        #[serde(alias = "id")]
        conv: String,
    },
    /// Retrieve list of all conversations with full overview metadata.
    #[serde(alias = "list_overview")]
    ListOverviewConversations {
        /// Include archived conversations (`default: false`).
        #[serde(default)]
        include_archived: bool,
    },
    /// Export a conversation handoff capsule URI (`L95.F.2`).
    #[serde(alias = "export_handoff")]
    ExportConversationHandoff {
        /// Conversation ID.
        #[serde(alias = "id")]
        conv: String,
    },
    /// Import or CRDT-merge a conversation handoff capsule URI (`L95.F.2`).
    #[serde(alias = "import_handoff")]
    ImportConversationHandoff {
        /// Handoff capsule URI.
        #[serde(alias = "capsule_json")]
        handoff_uri: String,
    },
}

async fn execute_conversation_mutation_rpc(
    req: ConversationRpcRequest,
) -> Result<Option<String>, String> {
    match req {
        ConversationRpcRequest::ForkConversation {
            conv,
            from_message_id,
            title,
        } => {
            let summary = fork_conversation(conv, from_message_id, title)
                .await
                .map_err(|err| err.to_string())?;
            serde_json::to_string(&summary)
                .map(Some)
                .map_err(|err| err.to_string())
        }
        ConversationRpcRequest::SetConversationPinned { conv, pinned } => {
            let summary = set_conversation_pinned(conv, pinned)
                .await
                .map_err(|err| err.to_string())?;
            serde_json::to_string(&summary)
                .map(Some)
                .map_err(|err| err.to_string())
        }
        ConversationRpcRequest::RenameConversation { conv, title } => {
            let summary = run_boundary_async(|| async move {
                let conv_id = ConversationId::try_from(conv.as_str())?;
                let app = get_app()?;
                app.update_conversation_title(&conv_id, &title).await
            })
            .await
            .map_err(|err| err.to_string())?;
            serde_json::to_string(&summary)
                .map(Some)
                .map_err(|err| err.to_string())
        }
        ConversationRpcRequest::SetConversationArchived { conv, archived } => {
            #[derive(serde::Serialize)]
            struct ArchivedConversationWire {
                #[serde(flatten)]
                summary: ConversationSummary,
                archived: bool,
            }

            let summary = set_conversation_archived(conv, archived)
                .await
                .map_err(|err| err.to_string())?;
            serde_json::to_string(&ArchivedConversationWire { summary, archived })
                .map(Some)
                .map_err(|err| err.to_string())
        }
        ConversationRpcRequest::MarkConversationReadAt { conv, message_id } => {
            let clean_msg = message_id.filter(|s| !s.trim().is_empty());
            let summary = mark_conversation_read_at(conv, clean_msg)
                .await
                .map_err(|err| err.to_string())?;
            serde_json::to_string(&summary)
                .map(Some)
                .map_err(|err| err.to_string())
        }
        ConversationRpcRequest::MarkConversationUnread { conv } => {
            let summary = mark_conversation_unread(conv)
                .await
                .map_err(|err| err.to_string())?;
            serde_json::to_string(&summary)
                .map(Some)
                .map_err(|err| err.to_string())
        }
        ConversationRpcRequest::GetConversationDetails { .. }
        | ConversationRpcRequest::ListOverviewConversations { .. }
        | ConversationRpcRequest::ExportConversationHandoff { .. }
        | ConversationRpcRequest::ImportConversationHandoff { .. } => Ok(None),
    }
}

async fn execute_conversation_rpc_request(req: ConversationRpcRequest) -> Result<String, String> {
    if let Some(res) = execute_conversation_mutation_rpc(req.clone()).await? {
        return Ok(res);
    }
    match req {
        ConversationRpcRequest::GetConversationDetails { conv } => {
            let details = run_boundary_async(|| async move {
                let conv_id = ConversationId::try_from(conv.as_str())?;
                let app = get_app()?;
                let res = app.get_conversation_details(&conv_id).await;
                drop(app);
                res
            })
            .await
            .map_err(|err| err.to_string())?;
            serde_json::to_string(&details).map_err(|err| err.to_string())
        }
        ConversationRpcRequest::ListOverviewConversations { include_archived } => {
            let summaries = run_boundary_async(|| async move {
                let app = get_app()?;
                let all = app.sync_overview_from_store().await?;
                if include_archived {
                    Ok(all)
                } else {
                    Ok(all
                        .into_iter()
                        .filter(|c| !c.is_archived)
                        .collect::<Vec<_>>())
                }
            })
            .await
            .map_err(|err| err.to_string())?;
            let enriched: Vec<serde_json::Value> = summaries
                .iter()
                .map(ConversationSummary::to_overview_json_value_now)
                .collect();
            serde_json::to_string(&enriched).map_err(|err| err.to_string())
        }
        ConversationRpcRequest::ExportConversationHandoff { conv } => {
            #[derive(serde::Serialize)]
            struct ExportedHandoffWire<'a> {
                handoff_uri: &'a str,
                capsule_json: &'a str,
            }

            let uri = export_conversation_handoff(conv)
                .await
                .map_err(|err| err.to_string())?;
            serde_json::to_string(&ExportedHandoffWire {
                handoff_uri: &uri,
                capsule_json: &uri,
            })
            .map_err(|err| err.to_string())
        }
        ConversationRpcRequest::ImportConversationHandoff { handoff_uri } => {
            let summary = import_conversation_handoff(handoff_uri)
                .await
                .map_err(|err| err.to_string())?;
            let mut val = serde_json::to_value(&summary).map_err(|err| err.to_string())?;
            if let Some(obj) = val.as_object_mut() {
                obj.insert(
                    "conversation_id".to_owned(),
                    serde_json::Value::String(summary.id.0),
                );
            }
            serde_json::to_string(&val).map_err(|err| err.to_string())
        }
        ConversationRpcRequest::ForkConversation { .. }
        | ConversationRpcRequest::SetConversationPinned { .. }
        | ConversationRpcRequest::RenameConversation { .. }
        | ConversationRpcRequest::SetConversationArchived { .. }
        | ConversationRpcRequest::MarkConversationReadAt { .. }
        | ConversationRpcRequest::MarkConversationUnread { .. } => {
            Err("Unhandled conversation mutation RPC".to_owned())
        }
    }
}

/// Executes a [`ConversationRpcRequest`] encoded as JSON and returns the JSON response (`L139.A.5`).
///
/// # Errors
/// Returns an error string if the request JSON is invalid, the app is uninitialized, or the operation fails.
#[flutter_rust_bridge::frb(ignore)]
pub fn handle_conversation_rpc_json(payload: &str) -> Result<String, String> {
    let req: ConversationRpcRequest = serde_json::from_str(payload)
        .map_err(|err| format!("invalid ConversationRpcRequest: {err}"))?;
    crate::domain_ffi::run_domain_rpc_async(execute_conversation_rpc_request(req))
}
