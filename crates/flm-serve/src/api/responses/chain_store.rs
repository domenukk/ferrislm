//! Bounded, tenant-isolated conversation chain store for `POST /v1/responses` `previous_response_id`.

#![forbid(unsafe_code)]

use std::{
    collections::VecDeque,
    sync::{Arc, Mutex, OnceLock, Weak},
};

use axum::http::{HeaderMap, header};
use flm_tokenizer::chat_template::{ChatMessage, ChatRole};
use serde::Serialize;
use sha2::{Digest, Sha256};

use crate::{auth_keys::NamedApiKey, error::ApiError, state::AppState};

const MAX_CHAINS_PER_SERVER: usize = 256;
const CHAIN_SESSION_PREFIX: &str = "resp_chain_";
const ANONYMOUS_TENANT_KEY: &str = "anon";

#[derive(Clone, Debug)]
struct StoredChainEntry {
    state_weak: Weak<AppState>,
    state_addr: usize,
    tenant_key: String,
    response_id: String,
    root_session_id: String,
    messages: Vec<ChatMessage>,
}

#[derive(Debug, Serialize)]
struct RecordedToolCallEnvelope<'a> {
    id: &'a str,
    name: &'a str,
    arguments: &'a str,
}

static RESPONSES_CHAIN_STORE: OnceLock<Mutex<VecDeque<StoredChainEntry>>> = OnceLock::new();

fn lock_store() -> std::sync::MutexGuard<'static, VecDeque<StoredChainEntry>> {
    let mutex = RESPONSES_CHAIN_STORE.get_or_init(|| Mutex::new(VecDeque::new()));
    match mutex.lock() {
        Ok(guard) => guard,
        Err(poisoned) => {
            tracing::warn!("responses chain store lock poisoned; recovering inner ring");
            poisoned.into_inner()
        }
    }
}

/// Derives a tenant-scoped key from an authenticated `NamedApiKey` or raw `Authorization` header
/// so distinct bearer callers can never read or continue another tenant's `previous_response_id`.
#[must_use]
pub(super) fn resolve_responses_tenant_key(
    auth_key: Option<&NamedApiKey>,
    headers: &HeaderMap,
) -> String {
    if let Some(named) = auth_key {
        return format!("key:{}", named.name);
    }
    if let Some(raw_hdr) = headers.get(header::AUTHORIZATION) {
        match raw_hdr.to_str() {
            Ok(raw_auth) => {
                let trimmed = raw_auth.trim();
                if !trimmed.is_empty() {
                    let mut hasher = Sha256::new();
                    hasher.update(trimmed.as_bytes());
                    let digest_hex = hex::encode(hasher.finalize());
                    return format!("hdr:{digest_hex}");
                }
            }
            Err(err) => {
                tracing::debug!(
                    error = %err,
                    "Non-UTF8 Authorization header while deriving Responses tenant key"
                );
            }
        }
    }
    ANONYMOUS_TENANT_KEY.to_owned()
}

/// Resolves and prepends the prior conversation chain when `previous_response_id` is supplied,
/// failing loudly with `400 Bad Request` if the ID is unknown, expired, or owned by another tenant.
pub(super) fn resolve_chained_messages_and_session(
    state: &Arc<AppState>,
    tenant_key: &str,
    previous_response_id: Option<&str>,
    current_messages: Vec<ChatMessage>,
    explicit_session_id: Option<String>,
    new_resp_id: &str,
) -> Result<(Vec<ChatMessage>, Option<String>, String), ApiError> {
    let Some(prev_id) = previous_response_id
        .map(str::trim)
        .filter(|s| !s.is_empty())
    else {
        let root_session = explicit_session_id
            .clone()
            .unwrap_or_else(|| format!("{CHAIN_SESSION_PREFIX}{new_resp_id}"));
        let eff_session = explicit_session_id.or_else(|| Some(root_session.clone()));
        return Ok((current_messages, eff_session, root_session));
    };

    let state_addr = Arc::as_ptr(state) as usize;
    let state_weak = Arc::downgrade(state);
    let mut store = lock_store();
    store.retain(|e| e.state_weak.strong_count() > 0);

    let found = store.iter().find(|e| {
        e.state_addr == state_addr
            && Weak::ptr_eq(&e.state_weak, &state_weak)
            && e.tenant_key == tenant_key
            && e.response_id == prev_id
    });
    let Some(prior) = found.cloned() else {
        return Err(ApiError::bad_request(format!(
            "Unknown or expired previous_response_id '{prev_id}'"
        )));
    };
    drop(store);

    let has_new_leading_system = current_messages
        .first()
        .is_some_and(|m| m.role == ChatRole::System);
    let mut combined =
        Vec::with_capacity(prior.messages.len().saturating_add(current_messages.len()));
    for (idx, msg) in prior.messages.into_iter().enumerate() {
        if idx == 0 && has_new_leading_system && msg.role == ChatRole::System {
            continue;
        }
        combined.push(msg);
    }
    if has_new_leading_system && let Some(first_sys) = current_messages.first().cloned() {
        combined.insert(0, first_sys);
        combined.extend(current_messages.into_iter().skip(1));
    } else {
        combined.extend(current_messages);
    }

    let eff_session = explicit_session_id.or_else(|| Some(prior.root_session_id.clone()));
    Ok((combined, eff_session, prior.root_session_id))
}

/// Formats an assistant turn (text + optional `<tool_call>` envelopes) and records the completed
/// chain under `response_id` so subsequent `previous_response_id` turns continue seamlessly.
pub(super) fn record_completed_response_chain(
    state: &Arc<AppState>,
    tenant_key: String,
    response_id: String,
    root_session_id: String,
    mut history: Vec<ChatMessage>,
    clean_content: &str,
    tool_calls: &[(String, String, String)],
) {
    let mut assistant_body = clean_content.to_owned();
    for (call_id, name, args_json) in tool_calls {
        let envelope = RecordedToolCallEnvelope {
            id: call_id,
            name,
            arguments: args_json,
        };
        match serde_json::to_string(&envelope) {
            Ok(serialized) => {
                assistant_body.push_str("<tool_call>");
                assistant_body.push_str(&serialized);
                assistant_body.push_str("</tool_call>");
            }
            Err(err) => {
                tracing::warn!(error = %err, "Failed serializing tool_call envelope for response chain");
            }
        }
    }
    history.push(ChatMessage::new(ChatRole::Assistant, assistant_body));

    let state_addr = Arc::as_ptr(state) as usize;
    let state_weak = Arc::downgrade(state);
    let mut store = lock_store();
    store.retain(|e| e.state_weak.strong_count() > 0);
    let server_count = store
        .iter()
        .filter(|e| e.state_addr == state_addr && Weak::ptr_eq(&e.state_weak, &state_weak))
        .count();
    if server_count >= MAX_CHAINS_PER_SERVER
        && let Some(evict_pos) = store
            .iter()
            .position(|e| e.state_addr == state_addr && Weak::ptr_eq(&e.state_weak, &state_weak))
    {
        store.remove(evict_pos);
    }
    store.push_back(StoredChainEntry {
        state_weak,
        state_addr,
        tenant_key,
        response_id,
        root_session_id,
        messages: history,
    });
}
