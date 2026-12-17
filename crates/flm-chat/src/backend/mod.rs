//! Backend router and local-model failover coordinator (`L104.A.2`).

use std::sync::{Arc, Mutex, RwLock};

use flm_agent::{BackendCaps, ExecutionPath, InferenceBackend};

use crate::error::ChatError;
pub use crate::{
    remote_providers::{
        ANTHROPIC_API_KEY_HEADER, ANTHROPIC_API_VERSION_2023_06_01, ANTHROPIC_API_VERSION_HEADER,
        ANTHROPIC_MESSAGES_URL, ApiProviderProtocol, DEFAULT_ANTHROPIC_MAX_TOKENS,
        GEMINI_OPENAI_CHAT_URL, GEMINI_V1BETA_BASE_URL, MIN_ANTHROPIC_THINKING_BUDGET_TOKENS,
        MidStreamSseError, OPENAI_CHAT_COMPLETIONS_URL, OPENROUTER_CHAT_COMPLETIONS_URL,
        ProviderStreamAccumulator, build_anthropic_messages_body,
        build_anthropic_messages_body_with_context, build_provider_http_request,
        extract_mid_stream_sse_error, resolve_anthropic_messages_url,
    },
    remote_transport::{
        BrowserFetchChunkSource, BrowserFetchTransport, ConnectionStateCallback,
        DEFAULT_CHAT_COMPLETIONS_PATH, DEFAULT_CONNECT_TIMEOUT_MS, DEFAULT_REMOTE_CONTEXT_TOKENS,
        DEFAULT_RETRY_BASE_DELAY_MS, DEFAULT_RETRY_MAX_ATTEMPTS, DEFAULT_RETRY_MAX_DURATION_MS,
        DEFAULT_RETRY_MAX_SINGLE_DELAY_MS, DEFAULT_STREAM_CHUNK_IDLE_TIMEOUT_MS,
        HEADER_FLM_COMPLETION_ID, HEADER_FLM_RESUME_COMPLETION_ID, HEADER_FLM_RESUME_TOKENS,
        HEADER_FLM_SESSION, HEADER_FLM_STREAM_ID, HEADER_LAST_EVENT_ID, HttpClientTransport,
        HybridDelegationOutcome, HybridDelegationSpec, LiveRemoteGenerationHandle, ParsedSseDelta,
        RemoteConnectionState, RemoteErrorClassification, RemoteHttpBackend, RemoteHttpRequest,
        RemoteHttpResponse, RemoteQuotaSnapshot, ReqwestTransport, RetryPolicy, SSE_DATA_PREFIX,
        SSE_DONE_MARKER, SSE_EVENT_PREFIX, SSE_ID_PREFIX, SSE_KEEPALIVE_EVENT, SseFrame,
        SseLineParser, classify_remote_error, execute_hybrid_delegated_turn,
        parse_http_date_to_epoch_ms, parse_ratelimit_duration_ms, parse_retry_after_value,
        parse_sse_frame_delta,
    },
};

mod failover;
pub use failover::MockBackend;

/// Canonical model selector string for automatic per-turn model picking.
pub const MODEL_SELECTOR_AUTO: &str = "auto";
/// Canonical tier-prefixed model selector string for automatic per-turn model picking.
pub const MODEL_SELECTOR_TIER_AUTO: &str = "tier:auto";
/// Prefix for explicit tier-slot model selectors (`"tier:<slot>"`).
pub const MODEL_SELECTOR_TIER_PREFIX: &str = "tier:";

const AUTO_PICK_SAFETY_MARGIN_TOKENS: u32 = 256;
const AUTO_PICK_WORKHORSE_PROMPT_THRESHOLD_TOKENS: u32 = 512;
const AUTO_PICK_HEAVY_CONTEXT_THRESHOLD_TOKENS: u32 = 16_384;
const CHARS_PER_ESTIMATED_TOKEN_U32: usize = 4;

const HEAVY_SYNTHESIS_KEYWORDS: &[&str] = &[
    "summarize findings across",
    "across all nodes",
    "across all models",
    "synthesize",
    "architecture",
    "security review",
    "deep dive",
    "comprehensive",
];

const WORKHORSE_TOOL_OR_CODE_KEYWORDS: &[&str] = &[
    "compute",
    "calculate",
    "calculator",
    "implement",
    "refactor",
    "debug",
    "patch",
    "edit ",
    "write ",
    "compile",
];

/// Complexity classification used by [`BackendRouter::auto_pick_model_for_turn`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AutoPickComplexityTier {
    /// Fast, lightweight single-step query or status check (`Tiny` tier).
    Lightweight,
    /// Multi-step tool execution, calculation, or coding task (`Small` / `Medium` tier).
    Workhorse,
    /// Cross-node synthesis, architecture design, or large-context analysis (`Large` / `XLarge` tier).
    HeavySynthesis,
}

impl AutoPickComplexityTier {
    /// Classifies a prompt and estimated total context token count into an [`AutoPickComplexityTier`].
    #[must_use]
    pub fn classify(prompt_text: &str, estimated_total_tokens: u32) -> Self {
        let lower = prompt_text.to_ascii_lowercase();
        let prompt_tokens =
            match u32::try_from(prompt_text.len().div_ceil(CHARS_PER_ESTIMATED_TOKEN_U32)) {
                Ok(val) => val,
                Err(_overflow) => AUTO_PICK_WORKHORSE_PROMPT_THRESHOLD_TOKENS,
            };
        if estimated_total_tokens > AUTO_PICK_HEAVY_CONTEXT_THRESHOLD_TOKENS
            || HEAVY_SYNTHESIS_KEYWORDS.iter().any(|kw| lower.contains(kw))
        {
            Self::HeavySynthesis
        } else if prompt_tokens > AUTO_PICK_WORKHORSE_PROMPT_THRESHOLD_TOKENS
            || WORKHORSE_TOOL_OR_CODE_KEYWORDS
                .iter()
                .any(|kw| lower.contains(kw))
        {
            Self::Workhorse
        } else {
            Self::Lightweight
        }
    }
}

/// Circuit-breaker and local-model failover policy for [`BackendRouter`] (`L104.A.2`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FailoverPolicy {
    /// Propagate remote quota or offline failures directly without falling back to local inference.
    #[default]
    StrictRemote,
    /// When the primary remote backend fails with `QuotaExhausted` (`HTTP 402`, `insufficient_quota`,
    /// `daily_token_budget_exceeded`, `Retry-After > deadline`) or `Offline` (unreachable / deadline exceeded),
    /// automatically route the turn to the on-device local backend and record
    /// [`RemoteConnectionState::FellBackToLocal`].
    FallbackToLocalOnQuotaOrOffline,
}

/// `BackendTarget`
#[derive(Clone)]
pub enum BackendTarget {
    /// Local
    Local(Arc<dyn InferenceBackend>),
    /// Remote
    Remote(Arc<dyn InferenceBackend>),
}

impl std::fmt::Debug for BackendTarget {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Local(_) => f.write_str("BackendTarget::Local(<backend>)"),
            Self::Remote(_) => f.write_str("BackendTarget::Remote(<backend>)"),
        }
    }
}

fn is_quota_or_offline_failure(error_text: &str) -> bool {
    let classification = classify_remote_error(None, error_text, None, 0);
    if classification.is_quota_exhausted() {
        return true;
    }
    let lower = error_text.to_ascii_lowercase();
    lower.contains("quotaexhausted")
        || lower.contains("insufficient_quota")
        || lower.contains("daily_token_budget_exceeded")
        || lower.contains("total_token_budget_exceeded")
        || lower.contains("http 402")
        || lower.contains("offline:")
        || lower.contains("unreachable")
        || lower.contains("retry budget exhausted")
        || lower.contains("timed out")
        || lower.contains("timeout")
        || lower.contains("connection refused")
}

fn intern_backend_caps(caps: BackendCaps) -> &'static BackendCaps {
    static INTERNED_CAPS: std::sync::OnceLock<Mutex<Vec<&'static BackendCaps>>> =
        std::sync::OnceLock::new();
    let pool = INTERNED_CAPS.get_or_init(|| Mutex::new(Vec::new()));
    let mut guard = pool
        .lock()
        .unwrap_or_else(crate::db_recovery::recover_poisoned_lock);
    for &existing in guard.iter() {
        if existing.supports_reasoning == caps.supports_reasoning
            && existing.supports_tools == caps.supports_tools
            && existing.max_context_length == caps.max_context_length
            && existing.execution_path == caps.execution_path
        {
            return existing;
        }
    }
    let leaked: &'static BackendCaps = Box::leak(Box::new(caps));
    guard.push(leaked);
    leaked
}

/// `BackendRouter`
#[derive(Debug)]
pub struct BackendRouter {
    active: Arc<RwLock<Arc<dyn InferenceBackend>>>,
    local_fallback: Arc<RwLock<Option<Arc<dyn InferenceBackend>>>>,
    local_backends_by_model:
        Arc<RwLock<std::collections::BTreeMap<String, Arc<dyn InferenceBackend>>>>,
    remote_subagent: Arc<RwLock<Option<Arc<RemoteHttpBackend>>>>,
    compaction_backend: Arc<RwLock<Option<Arc<dyn InferenceBackend>>>>,
    failover_policy: Arc<RwLock<FailoverPolicy>>,
    connection_state: Arc<RwLock<RemoteConnectionState>>,
    connection_state_history: Arc<Mutex<Vec<RemoteConnectionState>>>,
    quota_exhausted_models: Arc<RwLock<std::collections::BTreeSet<String>>>,
    leaked_caps: Arc<RwLock<&'static BackendCaps>>,
    #[cfg(all(not(target_arch = "wasm32"), feature = "local-inference"))]
    session_registry: Arc<RwLock<Option<Arc<Mutex<flm_runtime::SessionRegistry>>>>>,
}

impl BackendRouter {
    /// Creates a new `BackendRouter` initialized with `initial`.
    #[must_use]
    pub fn new(initial: Arc<dyn InferenceBackend>) -> Self {
        let caps = initial.caps().clone();
        let mut initial_map = std::collections::BTreeMap::new();
        let initial_local = if caps.execution_path == ExecutionPath::Remote {
            None
        } else {
            let model_key = initial.model_id().trim().to_ascii_lowercase();
            if !model_key.is_empty() {
                initial_map.insert(model_key, Arc::clone(&initial));
            }
            Some(Arc::clone(&initial))
        };
        Self {
            active: Arc::new(RwLock::new(initial)),
            local_fallback: Arc::new(RwLock::new(initial_local)),
            local_backends_by_model: Arc::new(RwLock::new(initial_map)),
            remote_subagent: Arc::new(RwLock::new(None)),
            compaction_backend: Arc::new(RwLock::new(None)),
            failover_policy: Arc::new(RwLock::new(FailoverPolicy::StrictRemote)),
            connection_state: Arc::new(RwLock::new(RemoteConnectionState::Connected)),
            connection_state_history: Arc::new(Mutex::new(vec![RemoteConnectionState::Connected])),
            quota_exhausted_models: Arc::new(RwLock::new(std::collections::BTreeSet::new())),
            leaked_caps: Arc::new(RwLock::new(intern_backend_caps(caps))),
            #[cfg(all(not(target_arch = "wasm32"), feature = "local-inference"))]
            session_registry: Arc::new(RwLock::new(None)),
        }
    }

    /// Configures the [`FailoverPolicy`] (`StrictRemote` vs `FallbackToLocalOnQuotaOrOffline`, `L104.A.2`).
    #[must_use]
    pub fn with_failover_policy(self, policy: FailoverPolicy) -> Self {
        self.set_failover_policy(policy);
        self
    }

    /// Updates the active [`FailoverPolicy`] (`L104.A.2`).
    pub fn set_failover_policy(&self, policy: FailoverPolicy) {
        let mut guard = self
            .failover_policy
            .write()
            .unwrap_or_else(crate::db_recovery::recover_poisoned_lock);
        *guard = policy;
    }

    /// Returns the currently configured [`FailoverPolicy`] (`L104.A.2`).
    #[must_use]
    pub fn failover_policy(&self) -> FailoverPolicy {
        *self
            .failover_policy
            .read()
            .unwrap_or_else(crate::db_recovery::recover_poisoned_lock)
    }

    /// Registers an on-device local backend used for automatic failover when [`FailoverPolicy::FallbackToLocalOnQuotaOrOffline`] is active.
    #[must_use]
    pub fn with_local_fallback_backend(self, local: Arc<dyn InferenceBackend>) -> Self {
        self.set_local_fallback_backend(local);
        self
    }

    /// Sets the on-device local fallback backend (`L104.A.2`).
    pub fn set_local_fallback_backend(&self, local: Arc<dyn InferenceBackend>) {
        let model_key = local.model_id().trim().to_ascii_lowercase();
        if !model_key.is_empty() {
            let mut map_guard = self
                .local_backends_by_model
                .write()
                .unwrap_or_else(crate::db_recovery::recover_poisoned_lock);
            map_guard.insert(model_key, Arc::clone(&local));
        }
        let mut guard = self
            .local_fallback
            .write()
            .unwrap_or_else(crate::db_recovery::recover_poisoned_lock);
        *guard = Some(local);
    }

    /// Returns the registered on-device local fallback backend, if any (`Wave R3`).
    #[must_use]
    pub fn local_fallback_backend(&self) -> Option<Arc<dyn InferenceBackend>> {
        self.local_fallback
            .read()
            .unwrap_or_else(crate::db_recovery::recover_poisoned_lock)
            .clone()
    }

    /// Returns a snapshot of all registered named local backends (`Wave R3`).
    #[must_use]
    pub fn local_backends_snapshot(
        &self,
    ) -> std::collections::BTreeMap<String, Arc<dyn InferenceBackend>> {
        self.local_backends_by_model
            .read()
            .unwrap_or_else(crate::db_recovery::recover_poisoned_lock)
            .clone()
    }

    /// Registers a named local backend for `model_id` without immediately switching the active backend.
    pub fn register_local_model_backend(&self, model_id: &str, local: Arc<dyn InferenceBackend>) {
        let key = model_id.trim().to_ascii_lowercase();
        if !key.is_empty() {
            let mut map_guard = self
                .local_backends_by_model
                .write()
                .unwrap_or_else(crate::db_recovery::recover_poisoned_lock);
            map_guard.insert(key, Arc::clone(&local));
        }
        let mut fallback_guard = self
            .local_fallback
            .write()
            .unwrap_or_else(crate::db_recovery::recover_poisoned_lock);
        if fallback_guard.is_none() {
            *fallback_guard = Some(local);
        }
    }

    /// Switches the active backend to the registered local backend for `model_id` (or the default local fallback
    /// if the active backend is currently remote/OS and matches `model_id`).
    ///
    /// # Errors
    /// Returns [`ChatError::Internal`] if internal locks are poisoned.
    pub fn switch_to_local_model(&self, model_id: &str) -> Result<bool, ChatError> {
        let key = model_id.trim().to_ascii_lowercase();
        let matched_local = {
            let map_guard = self
                .local_backends_by_model
                .read()
                .unwrap_or_else(crate::db_recovery::recover_poisoned_lock);
            map_guard.get(&key).cloned()
        };
        if let Some(local) = matched_local {
            self.switch_backend(BackendTarget::Local(local))?;
            return Ok(true);
        }
        let active_backend = self
            .active
            .read()
            .unwrap_or_else(crate::db_recovery::recover_poisoned_lock)
            .clone();
        if active_backend.caps().execution_path == ExecutionPath::Remote {
            let active_id = active_backend.model_id().trim().to_ascii_lowercase();
            if active_id == key || active_id.is_empty() {
                return Ok(true);
            }
            let fallback_opt = self
                .local_fallback
                .read()
                .unwrap_or_else(crate::db_recovery::recover_poisoned_lock)
                .clone();
            if let Some(fallback) = fallback_opt {
                let fb_id = fallback.model_id().trim().to_ascii_lowercase();
                if fb_id == key || (!fb_id.is_empty() && fb_id != "unconfigured") {
                    self.switch_backend(BackendTarget::Local(fallback))?;
                    return Ok(true);
                }
            }
        }
        Ok(false)
    }

    /// Returns the current [`RemoteConnectionState`] recorded by this router (`L104.A.2`, `L104.B.1`).
    #[must_use]
    pub fn connection_state(&self) -> RemoteConnectionState {
        self.connection_state
            .read()
            .unwrap_or_else(crate::db_recovery::recover_poisoned_lock)
            .clone()
    }

    /// Returns the chronological history of [`RemoteConnectionState`] transitions on this router.
    #[must_use]
    pub fn connection_state_history(&self) -> Vec<RemoteConnectionState> {
        self.connection_state_history
            .lock()
            .unwrap_or_else(crate::db_recovery::recover_poisoned_lock)
            .clone()
    }

    /// Returns the set of remote model identifiers currently recorded as quota-exhausted.
    #[must_use]
    pub fn quota_exhausted_models(&self) -> std::collections::BTreeSet<String> {
        self.quota_exhausted_models
            .read()
            .unwrap_or_else(crate::db_recovery::recover_poisoned_lock)
            .clone()
    }

    /// Marks `model_id` as quota-exhausted so `SmartTierScheduler` routes around it.
    pub fn mark_model_quota_exhausted(&self, model_id: &str) {
        let key = model_id.trim().to_ascii_lowercase();
        if !key.is_empty() && key != crate::names::MODEL_ID_UNCONFIGURED {
            self.quota_exhausted_models
                .write()
                .unwrap_or_else(crate::db_recovery::recover_poisoned_lock)
                .insert(key);
        }
    }

    /// Clears `model_id` from the quota-exhausted model set.
    pub fn clear_model_quota_exhausted(&self, model_id: &str) {
        let key = model_id.trim().to_ascii_lowercase();
        if !key.is_empty() {
            let mut guard = self
                .quota_exhausted_models
                .write()
                .unwrap_or_else(crate::db_recovery::recover_poisoned_lock);
            guard.remove(&key);
            if let Some((_, bare)) = key.split_once('/') {
                guard.remove(bare);
            }
        }
    }

    /// Records a [`RemoteConnectionState`] transition on this router.
    pub fn record_router_connection_state(&self, state: RemoteConnectionState) {
        let active_backend = self.active_backend();
        if active_backend.caps().execution_path == ExecutionPath::Remote {
            let active_id = active_backend.model_id();
            if state.is_quota_exhausted()
                || matches!(
                    &state,
                    RemoteConnectionState::FellBackToLocal { reason }
                        if classify_remote_error(None, reason, None, 0).is_quota_exhausted()
                )
            {
                self.mark_model_quota_exhausted(active_id);
            } else if state.is_connected() {
                self.clear_model_quota_exhausted(active_id);
            }
        }
        {
            let mut guard = self
                .connection_state
                .write()
                .unwrap_or_else(crate::db_recovery::recover_poisoned_lock);
            *guard = state.clone();
        }
        {
            let mut hist = self
                .connection_state_history
                .lock()
                .unwrap_or_else(crate::db_recovery::recover_poisoned_lock);
            if hist.last() != Some(&state) {
                hist.push(state.clone());
            }
        }
        let remote_opt = self
            .remote_subagent
            .read()
            .unwrap_or_else(crate::db_recovery::recover_poisoned_lock)
            .clone();
        if let Some(remote) = remote_opt {
            remote.record_connection_state(state);
        } else {
            crate::remote_transport::live_stream::publish_remote_transport_status(
                crate::remote_transport::live_stream::RemoteTransportStatusEvent {
                    state,
                    endpoint_url: String::new(),
                    model_id: String::new(),
                    reason: None,
                    buffering_tool_name: None,
                },
            );
        }
    }

    /// Configures a [`RemoteHttpBackend`] for hybrid subagent delegation.
    #[must_use]
    pub fn with_remote_subagent_backend(self, remote: Arc<RemoteHttpBackend>) -> Self {
        self.set_remote_subagent_backend(Some(remote));
        self
    }

    /// Sets or clears the [`RemoteHttpBackend`] used for hybrid subagent delegation (`Wave R3`).
    pub fn set_remote_subagent_backend(&self, remote: Option<Arc<RemoteHttpBackend>>) {
        let mut guard = self
            .remote_subagent
            .write()
            .unwrap_or_else(crate::db_recovery::recover_poisoned_lock);
        *guard = remote;
    }

    /// Attaches a [`flm_runtime::SessionRegistry`] for prefix-fork tracking (`L83.B.5`).
    #[cfg(all(not(target_arch = "wasm32"), feature = "local-inference"))]
    #[must_use]
    pub fn with_session_registry(self, registry: Arc<Mutex<flm_runtime::SessionRegistry>>) -> Self {
        self.set_session_registry(registry);
        self
    }

    /// Sets the attached [`flm_runtime::SessionRegistry`] (`L83.B.5`).
    #[cfg(all(not(target_arch = "wasm32"), feature = "local-inference"))]
    pub fn set_session_registry(&self, registry: Arc<Mutex<flm_runtime::SessionRegistry>>) {
        let mut guard = self
            .session_registry
            .write()
            .unwrap_or_else(crate::db_recovery::recover_poisoned_lock);
        *guard = Some(registry);
    }

    /// Returns the configured [`RemoteHttpBackend`] for hybrid subagent runs, if any.
    #[must_use]
    pub fn remote_subagent_backend(&self) -> Option<Arc<RemoteHttpBackend>> {
        self.remote_subagent
            .read()
            .unwrap_or_else(crate::db_recovery::recover_poisoned_lock)
            .clone()
    }

    /// Configures a dedicated [`InferenceBackend`] used for context compaction summarization.
    pub fn set_compaction_backend(&self, backend: Option<Arc<dyn InferenceBackend>>) {
        let mut guard = self
            .compaction_backend
            .write()
            .unwrap_or_else(crate::db_recovery::recover_poisoned_lock);
        *guard = backend;
    }

    /// Looks up a registered backend by `model_id` (case-insensitive).
    #[must_use]
    pub fn registered_backend_for_model(
        &self,
        model_id: &str,
    ) -> Option<Arc<dyn InferenceBackend>> {
        let key = model_id.trim().to_ascii_lowercase();
        if key.is_empty() {
            return None;
        }
        if let Some(found) = self
            .local_backends_by_model
            .read()
            .unwrap_or_else(crate::db_recovery::recover_poisoned_lock)
            .get(&key)
            .cloned()
        {
            return Some(found);
        }
        if let Some(comp) = self
            .compaction_backend
            .read()
            .unwrap_or_else(crate::db_recovery::recover_poisoned_lock)
            .clone()
            && comp.model_id().trim().eq_ignore_ascii_case(&key)
        {
            return Some(comp);
        }
        if let Some(rem) = self
            .remote_subagent
            .read()
            .unwrap_or_else(crate::db_recovery::recover_poisoned_lock)
            .clone()
            && rem.model_id().trim().eq_ignore_ascii_case(&key)
        {
            let dyn_rem: Arc<dyn InferenceBackend> = rem;
            return Some(dyn_rem);
        }
        if let Some(fb) = self
            .local_fallback
            .read()
            .unwrap_or_else(crate::db_recovery::recover_poisoned_lock)
            .clone()
            && fb.model_id().trim().eq_ignore_ascii_case(&key)
        {
            return Some(fb);
        }
        None
    }

    /// Returns the currently active [`InferenceBackend`].
    #[must_use]
    pub fn active_backend(&self) -> Arc<dyn InferenceBackend> {
        self.active
            .read()
            .unwrap_or_else(crate::db_recovery::recover_poisoned_lock)
            .clone()
    }

    /// Returns the model identifier of the currently mounted local weights backend, if any.
    #[must_use]
    pub fn mounted_local_model_id(&self) -> Option<String> {
        let active_backend = self.active_backend();
        if active_backend.caps().execution_path != ExecutionPath::Remote {
            let id = active_backend.model_id().trim();
            if !id.is_empty()
                && id != crate::names::MODEL_ID_UNCONFIGURED
                && !flm_config::is_os_system_model_id(id)
            {
                return Some(id.to_owned());
            }
        }
        let fallback_opt = self
            .local_fallback
            .read()
            .unwrap_or_else(crate::db_recovery::recover_poisoned_lock)
            .clone();
        if let Some(fb) = fallback_opt {
            let id = fb.model_id().trim();
            if !id.is_empty()
                && id != crate::names::MODEL_ID_UNCONFIGURED
                && !flm_config::is_os_system_model_id(id)
            {
                return Some(id.to_owned());
            }
        }
        None
    }

    /// Creates a [`BackendRouter`] view whose primary active backend is pinned to `primary`
    /// while sharing failover policy, local fallback, and connection state with `self`.
    #[must_use]
    pub fn pinned_to(&self, primary: Arc<dyn InferenceBackend>) -> Arc<Self> {
        let caps = primary.caps().clone();
        Arc::new(Self {
            active: Arc::new(RwLock::new(primary)),
            local_fallback: Arc::clone(&self.local_fallback),
            local_backends_by_model: Arc::clone(&self.local_backends_by_model),
            remote_subagent: Arc::clone(&self.remote_subagent),
            compaction_backend: Arc::clone(&self.compaction_backend),
            failover_policy: Arc::clone(&self.failover_policy),
            connection_state: Arc::clone(&self.connection_state),
            connection_state_history: Arc::clone(&self.connection_state_history),
            quota_exhausted_models: Arc::clone(&self.quota_exhausted_models),
            leaked_caps: Arc::new(RwLock::new(intern_backend_caps(caps))),
            #[cfg(all(not(target_arch = "wasm32"), feature = "local-inference"))]
            session_registry: Arc::clone(&self.session_registry),
        })
    }

    /// Returns all registered models sorted in ascending order of `(max_context_length, tier_rank, model_id)`.
    #[must_use]
    pub fn registered_models_sorted_by_capacity(&self) -> Vec<(String, Arc<dyn InferenceBackend>)> {
        let map_guard = self
            .local_backends_by_model
            .read()
            .unwrap_or_else(crate::db_recovery::recover_poisoned_lock);
        let mut entries: Vec<(String, Arc<dyn InferenceBackend>)> = map_guard
            .values()
            .map(|v| (v.model_id().trim().to_owned(), Arc::clone(v)))
            .filter(|(id, _)| !id.is_empty() && id != crate::names::MODEL_ID_UNCONFIGURED)
            .collect();
        drop(map_guard);
        if let Some(rem) = self.remote_subagent_backend() {
            let rem_id = rem.model_id().trim().to_owned();
            if !rem_id.is_empty()
                && !entries
                    .iter()
                    .any(|(id, _)| id.eq_ignore_ascii_case(&rem_id))
            {
                let dyn_rem: Arc<dyn InferenceBackend> = rem;
                entries.push((rem_id, dyn_rem));
            }
        }
        entries.sort_by(|(id_a, b_a), (id_b, b_b)| {
            #[cfg(not(target_arch = "wasm32"))]
            let tier_a = crate::models::derive_local_candidate_tier(id_a, 0).rank();
            #[cfg(target_arch = "wasm32")]
            let tier_a = flm_get::ModelSizeBucket::resolve_for_local_model(id_a, 0, 0, None)
                .to_tier_slot()
                .rank();
            #[cfg(not(target_arch = "wasm32"))]
            let tier_b = crate::models::derive_local_candidate_tier(id_b, 0).rank();
            #[cfg(target_arch = "wasm32")]
            let tier_b = flm_get::ModelSizeBucket::resolve_for_local_model(id_b, 0, 0, None)
                .to_tier_slot()
                .rank();
            b_a.caps()
                .max_context_length
                .get()
                .cmp(&b_b.caps().max_context_length.get())
                .then_with(|| tier_a.cmp(&tier_b))
                .then_with(|| id_a.cmp(id_b))
        });
        entries
    }

    /// Automatically picks the optimal registered model for a turn based on prompt complexity,
    /// tool/reasoning requirements, and required context capacity (`estimated_total_tokens`).
    #[must_use]
    pub fn auto_pick_model_for_turn(
        &self,
        prompt_text: &str,
        estimated_total_tokens: u32,
    ) -> Option<String> {
        let candidates = self.registered_models_sorted_by_capacity();
        if candidates.is_empty() {
            return None;
        }
        if candidates.len() == 1 {
            return candidates.first().map(|(id, _)| id.clone());
        }
        let complexity = AutoPickComplexityTier::classify(prompt_text, estimated_total_tokens);
        let prompt_tokens =
            match u32::try_from(prompt_text.len().div_ceil(CHARS_PER_ESTIMATED_TOKEN_U32)) {
                Ok(val) => val,
                Err(_overflow) => AUTO_PICK_SAFETY_MARGIN_TOKENS,
            };
        let min_needed_ctx = match complexity {
            AutoPickComplexityTier::Lightweight => {
                prompt_tokens.saturating_add(AUTO_PICK_SAFETY_MARGIN_TOKENS)
            }
            AutoPickComplexityTier::Workhorse | AutoPickComplexityTier::HeavySynthesis => {
                estimated_total_tokens.saturating_add(AUTO_PICK_SAFETY_MARGIN_TOKENS)
            }
        };
        let fitting: Vec<&(String, Arc<dyn InferenceBackend>)> = candidates
            .iter()
            .filter(|(_, b)| b.caps().max_context_length.get() >= min_needed_ctx)
            .collect();
        let pool: Vec<&(String, Arc<dyn InferenceBackend>)> = if fitting.is_empty() {
            candidates.iter().collect()
        } else {
            fitting
        };
        let chosen = match complexity {
            AutoPickComplexityTier::HeavySynthesis => pool.last().copied(),
            AutoPickComplexityTier::Workhorse => {
                let mid_idx = pool.len().div_euclid(2);
                pool.get(mid_idx).copied().or_else(|| pool.last().copied())
            }
            AutoPickComplexityTier::Lightweight => pool.first().copied(),
        };
        chosen.map(|(id, _)| id.clone())
    }

    /// Returns the best available [`InferenceBackend`] for summarizing evicted turns during
    /// context compaction (always selecting the highest-context registered model across
    /// `compaction_backend`, `remote_subagent`, `local_backends_by_model`, and `active`).
    #[must_use]
    pub fn best_compaction_backend(&self) -> Arc<dyn InferenceBackend> {
        let active = self
            .active
            .read()
            .unwrap_or_else(crate::db_recovery::recover_poisoned_lock)
            .clone();
        let mut best = active;
        if let Some(comp) = self
            .compaction_backend
            .read()
            .unwrap_or_else(crate::db_recovery::recover_poisoned_lock)
            .clone()
            && comp.caps().max_context_length.get() >= best.caps().max_context_length.get()
        {
            best = comp;
        }
        if let Some(rem) = self
            .remote_subagent
            .read()
            .unwrap_or_else(crate::db_recovery::recover_poisoned_lock)
            .clone()
            && rem.caps().max_context_length.get() > best.caps().max_context_length.get()
        {
            best = rem;
        }
        let map_guard = self
            .local_backends_by_model
            .read()
            .unwrap_or_else(crate::db_recovery::recover_poisoned_lock);
        for candidate in map_guard.values() {
            let cand_ctx = candidate.caps().max_context_length.get();
            let best_ctx = best.caps().max_context_length.get();
            if cand_ctx > best_ctx
                || (cand_ctx == best_ctx
                    && candidate.caps().supports_reasoning
                    && !best.caps().supports_reasoning)
            {
                best = Arc::clone(candidate);
            }
        }
        drop(map_guard);
        best
    }

    /// Returns a dedicated [`InferenceBackend`] for compaction summarization when an explicit
    /// `compaction_backend` or a higher-capacity model than the active backend is registered.
    #[must_use]
    pub fn explicit_compaction_backend(&self) -> Option<Arc<dyn InferenceBackend>> {
        let active = self
            .active
            .read()
            .unwrap_or_else(crate::db_recovery::recover_poisoned_lock)
            .clone();
        let best = self.best_compaction_backend();
        if best.caps().max_context_length.get() > active.caps().max_context_length.get() {
            return Some(best);
        }
        let explicit_opt = self
            .compaction_backend
            .read()
            .unwrap_or_else(crate::db_recovery::recover_poisoned_lock)
            .clone();
        explicit_opt.filter(|comp| {
            comp.caps().max_context_length.get() >= active.caps().max_context_length.get()
        })
    }

    /// Switches the active backend target.
    ///
    /// When switching from a larger-context backend to a smaller-context backend, retains the
    /// previous higher-capacity backend in `compaction_backend` (unless already set to an even
    /// larger model) so mid-conversation context downsizing can summarize history using the
    /// larger-context model.
    ///
    /// # Errors
    /// Returns `ChatError::Internal` if the internal lock is poisoned.
    pub fn switch_backend(&self, target: BackendTarget) -> Result<(), ChatError> {
        let new_backend: Arc<dyn InferenceBackend> = match target {
            BackendTarget::Local(backend) => {
                self.set_local_fallback_backend(Arc::clone(&backend));
                backend
            }
            BackendTarget::Remote(backend) => backend,
        };

        let prev_active = self
            .active
            .read()
            .map_err(|e| ChatError::Internal {
                details: format!("Lock poisoned: {e}"),
            })?
            .clone();
        #[cfg(all(not(target_arch = "wasm32"), feature = "local-inference"))]
        let swapped_active = !Arc::ptr_eq(&prev_active, &new_backend);
        if prev_active.caps().max_context_length.get() > new_backend.caps().max_context_length.get()
            && prev_active.model_id() != "unconfigured"
        {
            let mut comp_guard = self
                .compaction_backend
                .write()
                .unwrap_or_else(crate::db_recovery::recover_poisoned_lock);
            let should_update = comp_guard.as_ref().is_none_or(|existing| {
                prev_active.caps().max_context_length.get()
                    >= existing.caps().max_context_length.get()
            });
            if should_update {
                *comp_guard = Some(prev_active);
            }
        }

        let new_caps = intern_backend_caps(new_backend.caps().clone());
        *self.leaked_caps.write().map_err(|e| ChatError::Internal {
            details: format!("Lock poisoned: {e}"),
        })? = new_caps;
        *self.active.write().map_err(|e| ChatError::Internal {
            details: format!("Lock poisoned: {e}"),
        })? = new_backend;
        #[cfg(all(not(target_arch = "wasm32"), feature = "local-inference"))]
        if swapped_active {
            crate::turn::tier_router::global_triage_prefix_cache().clear();
        }
        Ok(())
    }

    /// Clears all retained local backend references (`local_backends_by_model`, `local_fallback`,
    /// `compaction_backend`, and `active`) and installs `replacement` as the active backend so
    /// previous on-device `Engine` and `SlotPool` buffers are dropped before mounting a new model.
    ///
    /// # Errors
    /// Returns `ChatError::Internal` if an internal lock is poisoned.
    pub fn clear_local_backends(
        &self,
        replacement: Arc<dyn InferenceBackend>,
    ) -> Result<(), ChatError> {
        self.local_backends_by_model
            .write()
            .map_err(|e| ChatError::Internal {
                details: format!("Lock poisoned: {e}"),
            })?
            .clear();
        *self
            .local_fallback
            .write()
            .map_err(|e| ChatError::Internal {
                details: format!("Lock poisoned: {e}"),
            })? = None;
        *self
            .compaction_backend
            .write()
            .map_err(|e| ChatError::Internal {
                details: format!("Lock poisoned: {e}"),
            })? = None;
        let new_caps = intern_backend_caps(replacement.caps().clone());
        *self.leaked_caps.write().map_err(|e| ChatError::Internal {
            details: format!("Lock poisoned: {e}"),
        })? = new_caps;
        *self.active.write().map_err(|e| ChatError::Internal {
            details: format!("Lock poisoned: {e}"),
        })? = replacement;
        #[cfg(all(not(target_arch = "wasm32"), feature = "local-inference"))]
        crate::turn::tier_router::global_triage_prefix_cache().clear();
        Ok(())
    }
}
