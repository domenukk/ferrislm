#![forbid(unsafe_code)]
//! Session state retrieval and persistence API entrypoints (`docs/design/persistence_and_resume.md` §3.3).

pub use flm_chat::{
    ChatError,
    session_state::{AdapterIdentity, ConversationPrefixLease, InFlightTurnRef},
};

use crate::{
    api::mirror::models::SessionState,
    state::{get_app, run_boundary_async},
};

/// Retrieves the persisted session state, if any was saved from a previous session.
///
/// # Errors
/// Returns [`ChatError`] if the app is uninitialized or reading from the store encounters an error.
pub async fn session_state_get() -> Result<Option<SessionState>, ChatError> {
    run_boundary_async(|| async move {
        let app = get_app()?;
        app.get_session_state().await
    })
    .await
}

/// Persists the active session state across restarts.
///
/// Flutter debounces writes at [`crate::names::SESSION_STATE_DEBOUNCE_MS`].
///
/// # Errors
/// Returns [`ChatError`] if the app is uninitialized or writing to the store encounters an error.
pub async fn session_state_put(state: SessionState) -> Result<(), ChatError> {
    run_boundary_async(|| async move {
        let app = get_app()?;
        app.put_session_state(&state).await
    })
    .await
}

/// Retrieves the active [`AdapterIdentity`] scoped to `conversation_id`, seeding from
/// `[session].default_adapter` if the conversation has not been seeded yet (`L82.B`).
///
/// # Errors
/// Returns [`ChatError`] if `conversation_id` is malformed, the app is uninitialized, or store access fails.
#[flutter_rust_bridge::frb(ignore)]
pub async fn session_conversation_adapter_get(
    conversation_id: String,
) -> Result<Option<AdapterIdentity>, ChatError> {
    run_boundary_async(|| async move {
        let app = get_app()?;
        let conv_id = flm_chat::ConversationId::try_from(conversation_id.as_str())?;
        let res = app.get_conversation_adapter(&conv_id).await;
        drop(conv_id);
        drop(app);
        res
    })
    .await
}

/// Switches the active [`AdapterIdentity`] scoped to `conversation_id`, invalidating ONLY
/// that conversation's prefix cache lease (`L82.B`).
///
/// # Errors
/// Returns [`ChatError`] if `conversation_id` is malformed, the app is uninitialized, or store access fails.
#[flutter_rust_bridge::frb(ignore)]
pub async fn session_conversation_adapter_set(
    conversation_id: String,
    adapter: Option<AdapterIdentity>,
) -> Result<ConversationPrefixLease, ChatError> {
    run_boundary_async(|| async move {
        let app = get_app()?;
        let conv_id = flm_chat::ConversationId::try_from(conversation_id.as_str())?;
        let res = app.set_conversation_adapter(&conv_id, adapter).await;
        drop(conv_id);
        drop(app);
        res
    })
    .await
}

/// Retrieves the [`ConversationPrefixLease`] scoped to `conversation_id` (`L82.B`).
///
/// # Errors
/// Returns [`ChatError`] if `conversation_id` is malformed, the app is uninitialized, or store access fails.
pub async fn session_conversation_prefix_lease_get(
    conversation_id: String,
) -> Result<Option<ConversationPrefixLease>, ChatError> {
    run_boundary_async(|| async move {
        let app = get_app()?;
        let conv_id = flm_chat::ConversationId::try_from(conversation_id.as_str())?;
        let res = app.get_conversation_prefix_lease(&conv_id).await;
        drop(conv_id);
        drop(app);
        res
    })
    .await
}

/// Retrieves the active [`AdapterIdentity`] scoped to `conversation_id` (`L82.B`).
///
/// # Errors
/// Returns [`ChatError`] if `conversation_id` is malformed, the app is uninitialized, or store access fails.
pub async fn get_conversation_adapter(
    conversation_id: String,
) -> Result<Option<AdapterIdentity>, ChatError> {
    session_conversation_adapter_get(conversation_id).await
}

/// Switches the active [`AdapterIdentity`] scoped to `conversation_id`, invalidating ONLY
/// that conversation's prefix cache lease (`L82.B`).
///
/// # Errors
/// Returns [`ChatError`] if `conversation_id` is malformed, the app is uninitialized, or store access fails.
pub async fn set_conversation_adapter(
    conversation_id: String,
    adapter: Option<AdapterIdentity>,
) -> Result<ConversationPrefixLease, ChatError> {
    session_conversation_adapter_set(conversation_id, adapter).await
}
