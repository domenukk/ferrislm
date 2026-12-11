//! Asynchronous background title generation for newly initiated conversations.

use std::sync::Arc;

use flm_agent::{
    ContentPart, GenerateRequest, InferenceBackend, Message, MessageMeta, Role, RunPriority,
    SessionExecutionMode, SessionId, TokenCount,
};
pub use flm_agent::{
    names::{
        DEFAULT_TITLE_MAX_TOKENS, DEFAULT_TITLE_TEMPERATURE, DEFAULT_TITLE_TOP_P,
        MAX_INPUT_SNIPPET_CHARS, MAX_TITLE_CHARS, MAX_TITLE_WORDS, MIN_TITLE_WORDS,
        TASK_KIND_TITLE_GEN as TITLE_GEN_SESSION_PREFIX,
    },
    prompts::{build_title_prompt, sanitize_title},
};

use crate::{
    error::ChatError,
    names::{
        DEFAULT_CONVERSATION_TITLE, ERR_EMPTY_SYNTHESIZED_TITLE, ERR_TITLE_GEN_FAILED_PREFIX,
        INCOGNITO_CONVERSATION_ID_PREFIX, SESSION_ID_SEPARATOR, WORD_SEPARATOR,
    },
    tree::ConversationTree,
    types::{ConversationId, MessageId},
};

/// Determines whether a conversation tree requires auto-title generation.
#[must_use]
pub fn should_generate_title(tree: &ConversationTree) -> bool {
    let active_messages = tree.active_messages();
    let first_user_text = active_messages
        .iter()
        .find(|m| m.role == Role::User)
        .map(|m| {
            m.content
                .iter()
                .filter_map(|p| match p {
                    ContentPart::Text(t) => Some(t.as_str()),
                    _ => None,
                })
                .collect::<Vec<_>>()
                .join(WORD_SEPARATOR)
        });

    let title_trimmed = tree.title.trim();
    let is_default = title_trimmed.is_empty()
        || title_trimmed == DEFAULT_CONVERSATION_TITLE
        || first_user_text.as_deref().map(str::trim) == Some(title_trimmed);

    if !is_default {
        return false;
    }

    let has_user = active_messages.iter().any(|m| m.role == Role::User);
    let has_assistant = active_messages
        .iter()
        .any(|m| m.role == Role::Assistant && !m.content.is_empty());

    has_user && has_assistant
}

/// Whether a finished turn may refine its instant title with a background LLM call on a backend
/// that reports `streams_weights_from_storage`.
///
/// On a mobile device serving a model whose weights stream from storage, the background turn
/// competes with the user's next turn for the same memory budget and expert slots (a second
/// decode state plus evicted experts), so the instant title is kept there. Every other context
/// (desktop, server, resident models on mobile) refines the title with the model.
#[must_use]
pub fn background_title_gen_allowed(
    is_mobile: bool,
    streams_weights_from_storage: Option<bool>,
) -> bool {
    !(is_mobile && streams_weights_from_storage == Some(true))
}

/// Prefix-cache reuse policy for background title generation (`L83.B.6`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TitleGenPrefixPolicy {
    /// Whether to look up and fork the conversation's cached prefix from `RadixKvCache`.
    pub lookup_prefix_cache: bool,
    /// Whether to persist a separate session entry after title synthesis completes.
    pub persist_session: bool,
}

impl TitleGenPrefixPolicy {
    /// Ephemeral fork-only `RadixKvCache` lookup (`lookup_prefix_cache: true, persist_session: false`) for non-incognito conversations (`L83.B.6`).
    pub const EPHEMERAL_FORK_ONLY: Self = Self {
        lookup_prefix_cache: true,
        persist_session: false,
    };

    /// Strictly isolated execution (`lookup_prefix_cache: false, persist_session: false`) for incognito conversations.
    pub const INCOGNITO_ISOLATED: Self = Self {
        lookup_prefix_cache: false,
        persist_session: false,
    };

    /// Derive the prefix policy for `conv_id`.
    #[must_use]
    pub fn for_conversation(conv_id: &ConversationId) -> Self {
        if conv_id
            .as_str()
            .starts_with(INCOGNITO_CONVERSATION_ID_PREFIX)
        {
            Self::INCOGNITO_ISOLATED
        } else {
            Self::EPHEMERAL_FORK_ONLY
        }
    }
}

fn format_title_session_id(conv_id: &ConversationId) -> SessionId {
    let conv_str = conv_id.as_str();
    let mut sid = String::with_capacity(
        TITLE_GEN_SESSION_PREFIX.len() + SESSION_ID_SEPARATOR.len() + conv_str.len(),
    );
    sid.push_str(TITLE_GEN_SESSION_PREFIX);
    sid.push_str(SESSION_ID_SEPARATOR);
    sid.push_str(conv_str);
    SessionId::new(sid)
}

/// Executes title synthesis against the inference backend.
///
/// # Errors
/// Returns [`ChatError`] if backend generation fails or yields an empty title.
pub async fn execute_title_gen(
    backend: &Arc<dyn InferenceBackend>,
    conv_id: &ConversationId,
    user_text: &str,
    asst_text: &str,
) -> Result<String, ChatError> {
    let prompt_text = build_title_prompt(user_text, asst_text);
    let prefix_policy = TitleGenPrefixPolicy::for_conversation(conv_id);
    let mode = if prefix_policy.lookup_prefix_cache {
        SessionExecutionMode::Standard
    } else {
        SessionExecutionMode::Anonymous
    };
    let req = GenerateRequest {
        messages: vec![Message {
            id: MessageId::new(uuid::Uuid::new_v4().to_string()),
            role: Role::User,
            content: vec![ContentPart::Text(prompt_text)],
            meta: MessageMeta::default(),
        }],
        temperature: DEFAULT_TITLE_TEMPERATURE,
        top_p: DEFAULT_TITLE_TOP_P,
        repetition_penalty: None,
        top_k: None,
        min_p: None,
        max_tokens: Some(TokenCount::new(DEFAULT_TITLE_MAX_TOKENS)),
        session_id: Some(format_title_session_id(conv_id)),
        priority: RunPriority::Bulk,
        mode,
        enable_thinking: Some(false),
        reasoning_budget: None,
        seed: None,
        partial_token_ids: None,
        tools: Vec::new(),
        tool_choice: None,
        grammar_schema: None,
    };

    let mut handle = backend.generate(req).await.map_err(|e| {
        let mut details = String::with_capacity(ERR_TITLE_GEN_FAILED_PREFIX.len() + e.len());
        details.push_str(ERR_TITLE_GEN_FAILED_PREFIX);
        details.push_str(&e);
        ChatError::BackendError { details }
    })?;

    let mut accumulated = String::new();
    while let Some(ev) = handle.next_event().await {
        if let flm_agent::TokenEvent::Content(chunk) = ev {
            accumulated.push_str(&chunk);
        }
    }

    sanitize_title(&accumulated).ok_or_else(|| ChatError::Internal {
        details: ERR_EMPTY_SYNTHESIZED_TITLE.to_owned(),
    })
}

/// Spawns an asynchronous background task to synthesize and persist a conversation title.
pub(crate) fn spawn_title_gen_task(
    app: Arc<crate::app::ChatAppInner>,
    backend: Arc<dyn InferenceBackend>,
    conv_id: ConversationId,
    user_text: String,
    asst_text: String,
) {
    crate::ownership::spawn_background_owned(
        None,
        crate::ownership::AsyncTaskKind::BackgroundJob,
        async move {
            let res = execute_title_gen(&backend, &conv_id, &user_text, &asst_text).await;
            drop(backend);
            match res {
                Ok(title) => {
                    let chat_app = crate::app::ChatApp { inner: app };
                    if let Err(e) = chat_app.update_conversation_title(&conv_id, &title).await {
                        tracing::warn!(%conv_id, error = %e, "failed updating conversation title");
                    } else {
                        tracing::info!(%conv_id, %title, "auto-generated conversation title");
                    }
                }
                Err(err) => {
                    tracing::debug!(%conv_id, error = %err, "title generation skipped or failed");
                }
            }
        },
    );
}
