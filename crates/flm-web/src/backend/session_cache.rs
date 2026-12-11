//! Bounded KV-session and inline-multimodal prefix reuse cache for [`super::WebLocalBackend`].

use std::{collections::VecDeque, sync::Mutex};

use flm_engine::{Engine, SessionState};

use crate::{
    error::{Result, WebError},
    prompt_media::{PreparedWebMultimodalPrompt, prefill_prepared_media_plan},
};

/// Maximum number of warm `SessionState` instances cached across multi-chat turns on desktop WebGPU tabs.
pub(super) const MAX_CACHED_WEB_SESSIONS: usize = 4;

/// Single-session recycling cap on mobile / sub-4 GiB browser tabs so multi-agent turns reuse one
/// pre-warmed `SessionState` via `reset()` instead of exceeding 32-bit Wasm / Android `lmkd` memory limits.
const MOBILE_MAX_CACHED_WEB_SESSIONS: usize = 1;

/// Tab available-memory threshold (`4 GiB`) separating mobile/constrained tabs from desktop tabs.
const MULTI_SESSION_TAB_BUDGET_THRESHOLD_BYTES: u64 = 4 * 1024 * 1024 * 1024;

#[must_use]
pub(super) fn max_cached_web_sessions() -> usize {
    match flm_common::sys_mem::host_reported_memory() {
        Some(mem) if mem.available_bytes <= MULTI_SESSION_TAB_BUDGET_THRESHOLD_BYTES => {
            MOBILE_MAX_CACHED_WEB_SESSIONS
        }
        _ => MAX_CACHED_WEB_SESSIONS,
    }
}

pub(super) struct CachedWebSession {
    pub(super) session_id: Option<flm_agent::types::SessionId>,
    pub(super) prefilled_media_digests: Vec<[u8; 32]>,
    pub(super) prefilled_media_static_ids: Vec<u32>,
    pub(super) prefilled_media_prefix_tokens: Vec<u32>,
    pub(super) state: SessionState,
}

struct WebMediaReuseKey<'a> {
    digests: &'a [[u8; 32]],
    static_prefix_ids: &'a [u32],
    trailing_tokens: &'a [u32],
}

pub(super) struct WebMediaCheckinMeta {
    digests: Vec<[u8; 32]>,
    static_prefix_ids: Vec<u32>,
    prefilled_prefix_tokens: Vec<u32>,
}

impl WebMediaCheckinMeta {
    pub(super) const fn empty() -> Self {
        Self {
            digests: Vec::new(),
            static_prefix_ids: Vec::new(),
            prefilled_prefix_tokens: Vec::new(),
        }
    }
}

struct CheckedOutWebSession {
    session: Box<SessionState>,
    reused_media_prefix_tokens: Vec<u32>,
}

pub(super) struct PreparedWebSession {
    pub(super) session: Box<SessionState>,
    pub(super) effective_prompt_ids: Vec<u32>,
    pub(super) checkin_meta: WebMediaCheckinMeta,
}

fn can_reuse_cached_prefix(entry: &CachedWebSession, media_key: &WebMediaReuseKey<'_>) -> bool {
    let hist_len = entry.state.token_history.len();
    if entry.prefilled_media_digests.as_slice() != media_key.digests
        || entry.prefilled_media_static_ids.as_slice() != media_key.static_prefix_ids
        || entry.state.step != hist_len
        || hist_len == 0
    {
        return false;
    }
    if media_key.digests.is_empty() {
        hist_len < media_key.trailing_tokens.len()
            && media_key
                .trailing_tokens
                .starts_with(&entry.state.token_history)
    } else {
        let prefix_len = entry.prefilled_media_prefix_tokens.len();
        prefix_len > 0
            && hist_len >= prefix_len
            && hist_len < prefix_len.saturating_add(media_key.trailing_tokens.len())
            && entry
                .state
                .token_history
                .starts_with(&entry.prefilled_media_prefix_tokens)
            && entry
                .state
                .token_history
                .get(prefix_len..)
                .is_some_and(|suffix| media_key.trailing_tokens.starts_with(suffix))
    }
}

fn common_prefix_len(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b.iter()).take_while(|(x, y)| x == y).count()
}

fn can_truncate_session_prefix(state: &SessionState) -> bool {
    if state.step != state.token_history.len() || state.token_history.is_empty() {
        return false;
    }
    let has_recurrent_layer = state.model_state.layers.iter().any(|layer| {
        matches!(
            layer,
            flm_model::model::state::LayerState::Kda { .. }
                | flm_model::model::state::LayerState::Mamba2(_)
                | flm_model::model::state::LayerState::Rwkv7(_)
        )
    });
    if has_recurrent_layer {
        return false;
    }
    let has_wrapped_ring = state.model_state.layers.iter().any(|layer| {
        if let flm_model::model::state::LayerState::Gqa(cache) = layer {
            matches!(
                cache.effective_layout(cache.max_seq_len),
                flm_model::modules::gqa::KvLayout::Ring { window, .. }
                    if window > 0
                        && (cache.physical_capacity(cache.max_seq_len) == 0
                            || cache.len() > cache.physical_capacity(cache.max_seq_len))
            )
        } else {
            false
        }
    });
    !has_wrapped_ring
}

fn try_truncate_cached_prefix(
    entry: &mut CachedWebSession,
    media_key: &WebMediaReuseKey<'_>,
) -> bool {
    if entry.prefilled_media_digests.as_slice() != media_key.digests
        || entry.prefilled_media_static_ids.as_slice() != media_key.static_prefix_ids
        || !can_truncate_session_prefix(&entry.state)
    {
        return false;
    }
    let target_lcp = if media_key.digests.is_empty() {
        common_prefix_len(&entry.state.token_history, media_key.trailing_tokens)
            .min(media_key.trailing_tokens.len().saturating_sub(1))
    } else {
        let prefix_len = entry.prefilled_media_prefix_tokens.len();
        if prefix_len == 0
            || media_key.trailing_tokens.is_empty()
            || entry.state.token_history.len() < prefix_len
            || !entry
                .state
                .token_history
                .starts_with(&entry.prefilled_media_prefix_tokens)
        {
            return false;
        }
        let Some(hist_suffix) = entry.state.token_history.get(prefix_len..) else {
            return false;
        };
        let suffix_lcp = common_prefix_len(hist_suffix, media_key.trailing_tokens)
            .min(media_key.trailing_tokens.len().saturating_sub(1));
        prefix_len.saturating_add(suffix_lcp)
    };
    if target_lcp == 0 {
        return false;
    }
    match entry.state.truncate_to(target_lcp) {
        Ok(()) => true,
        Err(err) => {
            tracing::warn!(
                error = %err,
                target_lcp,
                "Failed to truncate cached web session prefix; resetting session"
            );
            false
        }
    }
}

fn checkout_or_create_session(
    sessions_opt: Option<&Mutex<VecDeque<CachedWebSession>>>,
    engine: &Engine,
    session_id: Option<&flm_agent::types::SessionId>,
    media_key: &WebMediaReuseKey<'_>,
) -> Result<CheckedOutWebSession> {
    let mut checked_out_state: Option<SessionState> = None;
    let mut reused_media_prefix_tokens = Vec::new();
    if let Some(sessions_mutex) = sessions_opt {
        let session_cap = max_cached_web_sessions();
        match sessions_mutex.lock() {
            Ok(mut sessions) => {
                if let Some(req_sid) = session_id {
                    if let Some(idx) = sessions
                        .iter()
                        .position(|e| e.session_id.as_ref() == Some(req_sid))
                        && let Some(mut entry) = sessions.remove(idx)
                    {
                        if can_reuse_cached_prefix(&entry, media_key)
                            || try_truncate_cached_prefix(&mut entry, media_key)
                        {
                            reused_media_prefix_tokens = entry.prefilled_media_prefix_tokens;
                        } else {
                            entry.state.reset();
                        }
                        checked_out_state = Some(entry.state);
                    } else if let Some(idle_idx) = sessions.iter().position(|e| {
                        e.session_id.is_none()
                            && e.state.step == 0
                            && e.state.token_history.is_empty()
                    }) && let Some(entry) = sessions.remove(idle_idx)
                    {
                        checked_out_state = Some(entry.state);
                    } else if sessions.len() >= session_cap
                        && let Some(mut evicted) = sessions.pop_front()
                    {
                        evicted.state.reset();
                        checked_out_state = Some(evicted.state);
                    }
                } else if let Some(idle_idx) = sessions.iter().position(|e| {
                    e.session_id.is_none() && e.state.step == 0 && e.state.token_history.is_empty()
                }) {
                    checked_out_state = sessions.remove(idle_idx).map(|e| e.state);
                } else if sessions.len() >= session_cap
                    && let Some(mut evicted) = sessions.pop_front()
                {
                    evicted.state.reset();
                    checked_out_state = Some(evicted.state);
                }
            }
            Err(err) => {
                let mut sessions = err.into_inner();
                sessions.clear();
            }
        }
    }
    let session = Box::new(if let Some(sess) = checked_out_state {
        sess
    } else {
        engine
            .create_session()
            .map_err(|err| WebError::Engine(format!("Failed to create engine session: {err}")))?
    });
    Ok(CheckedOutWebSession {
        session,
        reused_media_prefix_tokens,
    })
}

pub(super) fn checkin_session(
    sessions_opt: Option<&Mutex<VecDeque<CachedWebSession>>>,
    session_id: Option<&flm_agent::types::SessionId>,
    media_meta: WebMediaCheckinMeta,
    session: SessionState,
) {
    if let Some(sessions_mutex) = sessions_opt {
        let session_cap = max_cached_web_sessions();
        let entry = CachedWebSession {
            session_id: session_id.cloned(),
            prefilled_media_digests: media_meta.digests,
            prefilled_media_static_ids: media_meta.static_prefix_ids,
            prefilled_media_prefix_tokens: media_meta.prefilled_prefix_tokens,
            state: session,
        };
        match sessions_mutex.lock() {
            Ok(mut sessions) => {
                if let Some(sid) = session_id {
                    sessions.retain(|e| e.session_id.as_ref() != Some(sid));
                }
                if sessions.len() >= session_cap {
                    sessions.pop_front();
                }
                sessions.push_back(entry);
            }
            Err(err) => {
                let mut sessions = err.into_inner();
                sessions.clear();
                sessions.push_back(entry);
            }
        }
    }
}

struct ResolvedMediaPromptInputs {
    media_plan: Option<flm_tokenizer::PromptPlan>,
    trailing_tokens: Vec<u32>,
    media_digests: Vec<[u8; 32]>,
    media_static_ids: Vec<u32>,
}

pub(super) fn prepare_session_and_prompt_ids(
    sessions_opt: Option<&Mutex<VecDeque<CachedWebSession>>>,
    engine: &Engine,
    session_id: Option<&flm_agent::types::SessionId>,
    text_prompt_ids: Vec<u32>,
    mm_prompt: Option<PreparedWebMultimodalPrompt>,
) -> Result<PreparedWebSession> {
    let resolved = match mm_prompt {
        Some(mm) => {
            let media_static_ids = mm.media_prefix_plan.ids().to_vec();
            ResolvedMediaPromptInputs {
                media_plan: Some(mm.media_prefix_plan),
                trailing_tokens: mm.trailing_suffix_tokens,
                media_digests: mm.media_digests,
                media_static_ids,
            }
        }
        None => ResolvedMediaPromptInputs {
            media_plan: None,
            trailing_tokens: text_prompt_ids,
            media_digests: Vec::new(),
            media_static_ids: Vec::new(),
        },
    };
    let reuse_key = WebMediaReuseKey {
        digests: &resolved.media_digests,
        static_prefix_ids: &resolved.media_static_ids,
        trailing_tokens: &resolved.trailing_tokens,
    };
    let CheckedOutWebSession {
        mut session,
        reused_media_prefix_tokens: mut prefilled_prefix_tokens,
    } = checkout_or_create_session(sessions_opt, engine, session_id, &reuse_key)?;
    let effective_prompt_ids = if let Some(ref media_plan) = resolved.media_plan {
        if session.step == 0 {
            prefill_prepared_media_plan(engine, media_plan, &mut session)?;
            prefilled_prefix_tokens.clone_from(&session.token_history);
        }
        let mut combined =
            Vec::with_capacity(prefilled_prefix_tokens.len() + resolved.trailing_tokens.len());
        combined.extend_from_slice(&prefilled_prefix_tokens);
        combined.extend_from_slice(&resolved.trailing_tokens);
        combined
    } else {
        resolved.trailing_tokens
    };
    Ok(PreparedWebSession {
        session,
        effective_prompt_ids,
        checkin_meta: WebMediaCheckinMeta {
            digests: resolved.media_digests,
            static_prefix_ids: resolved.media_static_ids,
            prefilled_prefix_tokens,
        },
    })
}
