//! Canonical Single Source of Truth for turn [`SessionId`] derivation (`L179.B`).
//!
//! Shared across prompt preparation ([`super::prepare_turn_request`]), multi-step Tool-Gap yield
//! handling (`turn_exec_tail::process_tool_invocations`), speculative prefill while typing
//! (`speculative_prefill::start_speculative_prefill`), and ephemeral `/btw` prefix-forking side
//! questions (`slash_btw_side::execute_btw_query`).

use std::sync::{
    Arc,
    atomic::{AtomicU64, Ordering},
};

use flm_agent::{InferenceBackend, Role};

use crate::{
    app::ChatAppInner,
    presets::Preset,
    run::{RunId, RunPriority, SessionExecutionMode},
    tree::ConversationTree,
    types::{PresetId, SessionId},
};

/// Separator between model id and execution path in preset fingerprint keys.
const FINGERPRINT_KEY_SEPARATOR: char = ':';

/// Session ID namespace delimiter separating parent session and child `/btw` fork scope.
const SESSION_SCOPE_SEPARATOR: char = ':';

const PRESET_ALIAS_HYPHEN: char = '-';
const PRESET_ALIAS_UNDERSCORE: char = '_';
const PRESET_ALIAS_HYPHEN_STR: &str = "-";
const PRESET_ALIAS_UNDERSCORE_STR: &str = "_";

/// Sub-scope tag identifying an ephemeral `/btw` side-question session forked from a parent turn.
pub const BTW_SESSION_SCOPE_TAG: &str = "btw";

/// Conversation ID prefix identifying incognito conversations that must never reuse shared cache.
pub const INCOGNITO_CONVERSATION_PREFIX: &str = "incognito";

static NEXT_BTW_FORK_NONCE: AtomicU64 = AtomicU64::new(1);

/// Fully resolved session scope, effective preset, scheduling policy, and backend for a turn step.
pub struct ResolvedTurnSession {
    /// Effective [`Preset`] after applying any active model override or model-switch tracking.
    pub preset: Preset,
    /// Active [`InferenceBackend`] serving this turn step.
    pub turn_backend: Arc<dyn InferenceBackend>,
    /// Resolved scheduling priority.
    pub priority: RunPriority,
    /// Resolved execution mode (`Standard`, `PlanReadOnly`, `Anonymous`, `Yolo`).
    pub mode: SessionExecutionMode,
    /// Explicit per-run thinking toggle override, if specified.
    pub enable_thinking_override: Option<bool>,
    /// Canonical scoped [`SessionId`] bound to `(conversation, active_branch, preset_fingerprint)`.
    pub scoped_session_id: SessionId,
    /// Effective [`flm_agent::GenerateRequest::session_id`] (`None` when `mode == Anonymous`, else `Some(scoped_session_id)`).
    pub request_session_id: Option<SessionId>,
    /// Raw 64-bit preset fingerprint matching [`Self::scoped_session_id`].
    pub preset_hash: u64,
}

impl std::fmt::Debug for ResolvedTurnSession {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ResolvedTurnSession")
            .field("scoped_session_id", &self.scoped_session_id)
            .field("request_session_id", &self.request_session_id)
            .field("preset_hash", &self.preset_hash)
            .field("priority", &self.priority)
            .field("mode", &self.mode)
            .finish_non_exhaustive()
    }
}

/// Derives the canonical scoped [`SessionId`] and raw 64-bit preset fingerprint for a turn (`L179.B`).
#[must_use]
pub fn derive_turn_session_id(
    tree: &ConversationTree,
    preset: &Preset,
    execution_path: &str,
    active_model_id: &str,
) -> (SessionId, u64) {
    let trimmed_model = active_model_id.trim();
    let fingerprint_model_key = if trimmed_model.is_empty() {
        execution_path.to_owned()
    } else {
        format!("{trimmed_model}{FINGERPRINT_KEY_SEPARATOR}{execution_path}")
    };
    let fingerprint = preset.fingerprint(&fingerprint_model_key);
    (
        SessionId::scoped(&tree.conversation_id, &tree.active_branch(), &fingerprint),
        fingerprint.get(),
    )
}

fn is_placeholder_default_model_id(model_id: &str) -> bool {
    let trimmed = model_id.trim();
    trimmed.is_empty()
        || trimmed == crate::names::MODEL_ID_LOCAL_DEFAULT
        || trimmed == crate::names::MODEL_ID_REMOTE_DEFAULT
}

fn latest_assistant_model_in_active_branch(tree: &ConversationTree) -> Option<String> {
    tree.active_messages().into_iter().rev().find_map(|msg| {
        if msg.role != Role::Assistant {
            return None;
        }
        msg.meta
            .model
            .map(|m| m.trim().to_owned())
            .filter(|m| !m.is_empty())
    })
}

fn lookup_agent_profile<'a>(
    agents: &'a flm_config::AgentsConfig,
    preset_id: &PresetId,
) -> Option<&'a flm_config::AgentProfileConfig> {
    let raw = preset_id.as_str().trim();
    if raw.is_empty() {
        return None;
    }
    if let Some(exact) = agents.get(raw) {
        return Some(exact);
    }
    if raw.contains(PRESET_ALIAS_UNDERSCORE) {
        let hyphenated = raw.replace(PRESET_ALIAS_UNDERSCORE, PRESET_ALIAS_HYPHEN_STR);
        if let Some(found) = agents.get(&hyphenated) {
            return Some(found);
        }
    }
    if raw.contains(PRESET_ALIAS_HYPHEN) {
        let underscored = raw.replace(PRESET_ALIAS_HYPHEN, PRESET_ALIAS_UNDERSCORE_STR);
        if let Some(found) = agents.get(&underscored) {
            return Some(found);
        }
    }
    let lower = raw.to_ascii_lowercase();
    let lower_hyphen = lower.replace(PRESET_ALIAS_UNDERSCORE, PRESET_ALIAS_HYPHEN_STR);
    let lower_under = lower.replace(PRESET_ALIAS_HYPHEN, PRESET_ALIAS_UNDERSCORE_STR);
    agents
        .profiles
        .iter()
        .find(|(k, _)| {
            k.eq_ignore_ascii_case(&lower)
                || k.eq_ignore_ascii_case(&lower_hyphen)
                || k.eq_ignore_ascii_case(&lower_under)
        })
        .map(|(_, profile)| profile)
}

async fn resolve_turn_preset(app: &ChatAppInner, preset_id: &PresetId) -> Preset {
    let snap_opt = match app.config_service.snapshot() {
        Ok(snap) => Some(snap),
        Err(err) => {
            tracing::debug!(
                error = %err,
                "config_service snapshot unavailable while resolving turn preset; using cold-start config"
            );
            None
        }
    };
    let live_cfg = snap_opt
        .as_ref()
        .map_or(&app.config.agent_config, |s| &s.config);

    let trimmed_preset = preset_id.as_str().trim();
    let effective_id = if trimmed_preset == crate::types::PRESET_NAME_ASSISTANT
        || trimmed_preset.eq_ignore_ascii_case("default")
    {
        match flm_config::ext_registry::ASSISTANT_ACTIVE_PRESET.get(&live_cfg.ext) {
            Ok(Some(active)) if !active.trim().is_empty() => PresetId::new(active.trim()),
            Ok(_) => PresetId::assistant(),
            Err(err) => {
                tracing::warn!(
                    error = %err,
                    "failed reading [ext].assistant.active_preset; keeping requested preset id"
                );
                PresetId::assistant()
            }
        }
    } else {
        preset_id.clone()
    };

    let presets_guard = app.presets.read().await;
    if let Some(registered) = presets_guard.get(&effective_id) {
        return registered.clone();
    }
    if let Some(profile) = lookup_agent_profile(&live_cfg.agents, &effective_id)
        .or_else(|| lookup_agent_profile(&app.config.agent_config.agents, &effective_id))
    {
        return Preset::from_agent_profile(&effective_id, profile);
    }

    tracing::warn!(
        requested_preset = %effective_id,
        "unknown preset id requested; falling back to built-in assistant preset"
    );
    presets_guard
        .get(&PresetId::assistant())
        .cloned()
        .unwrap_or_else(Preset::default_assistant)
}

/// Resolves the canonical [`ResolvedTurnSession`] for a conversation turn across prompt building,
/// multi-step tool-gap yield handlers, speculative prefill, and `/btw` prefix forks (`L179.B`).
pub async fn derive_turn_session(
    app: &ChatAppInner,
    preset_id: &PresetId,
    tree: &ConversationTree,
    run_id: Option<&RunId>,
) -> ResolvedTurnSession {
    let mut preset = resolve_turn_preset(app, preset_id).await;

    let (priority, mode, enable_thinking_override, run_model_id, has_explicit_run_model) =
        if let Some(r_id) = run_id
            && let Some(snap) = app.run_registry.get_snapshot(r_id).await
        {
            let explicit_model = {
                let trimmed = snap.spec.model.model.trim();
                (!trimmed.is_empty()).then(|| trimmed.to_owned())
            };
            let has_explicit = explicit_model.is_some();
            (
                snap.spec.priority,
                snap.spec.mode,
                snap.spec.enable_thinking_override,
                explicit_model,
                has_explicit,
            )
        } else {
            let is_fg =
                app.foreground_conversation.read().await.as_ref() == Some(&tree.conversation_id);
            let prio = if is_fg {
                RunPriority::Interactive
            } else {
                RunPriority::Background
            };
            let exec_mode = app.effective_session_mode(&tree.conversation_id);
            let prior_model = latest_assistant_model_in_active_branch(tree);
            (prio, exec_mode, None, prior_model, false)
        };

    let backend_selector = if has_explicit_run_model {
        run_model_id.as_deref().or(preset.model.as_deref())
    } else {
        preset.model.as_deref().or(run_model_id.as_deref())
    };
    let turn_backend = match backend_selector {
        Some(m) => app.backend_for_model(m),
        None => Arc::clone(&app.backend),
    };

    if let Some(spec_model) = run_model_id {
        let switched_from_prior_turn = preset.model.is_none()
            && tree.nodes.values().any(|n| {
                n.message.role == Role::Assistant
                    && n.message
                        .meta
                        .model
                        .as_deref()
                        .map(str::trim)
                        .filter(|m| !m.is_empty())
                        .is_some_and(|m| m != spec_model.as_str())
            });
        let overrides_preset_model = preset.model.as_ref().is_some_and(|pm| {
            pm != &spec_model
                && (has_explicit_run_model || !is_placeholder_default_model_id(&spec_model))
        });
        if overrides_preset_model || switched_from_prior_turn {
            preset.model = Some(spec_model);
        }
    }

    let execution_path = turn_backend.caps().execution_path.as_str();
    let active_model_id = turn_backend.model_id();
    let (scoped_session_id, preset_hash) =
        derive_turn_session_id(tree, &preset, execution_path, active_model_id);
    let request_session_id = if app.is_session_ephemeral(&tree.conversation_id, mode) {
        None
    } else {
        Some(scoped_session_id.clone())
    };

    ResolvedTurnSession {
        preset,
        turn_backend,
        priority,
        mode,
        enable_thinking_override,
        scoped_session_id,
        request_session_id,
        preset_hash,
    }
}

/// Derives a unique child [`SessionId`] scoped under `parent_session_id` for an ephemeral `/btw` call.
///
/// Allows backend prefix caches to share `parent_session_id`'s warm prefix without mutating it (`L179.B`).
#[must_use]
pub fn derive_btw_child_session_id(parent_session_id: &SessionId) -> SessionId {
    let nonce = NEXT_BTW_FORK_NONCE.fetch_add(1, Ordering::Relaxed);
    SessionId::new(format!(
        "{}{SESSION_SCOPE_SEPARATOR}{BTW_SESSION_SCOPE_TAG}{SESSION_SCOPE_SEPARATOR}{nonce}",
        parent_session_id.as_str()
    ))
}
