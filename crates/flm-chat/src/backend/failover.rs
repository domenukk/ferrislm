//! `InferenceBackend` delegation, quota/offline failover handle, and `MockBackend` for [`super::BackendRouter`].

use std::{
    future::Future,
    pin::Pin,
    sync::{Arc, Mutex, RwLock},
    task::{Context, Poll},
};

use flm_agent::{
    BackendCaps, ExecutionPath, GenerateFuture, GenerateRequest, InferenceBackend,
    agent_loop::YieldHandler,
    backend::{GenerationHandle, NextEventFuture, PrefixAnchor, TokenEvent},
    types::SessionId,
};

use super::{
    BackendRouter, FailoverPolicy, RemoteConnectionState, RemoteHttpBackend, classify_remote_error,
    is_quota_or_offline_failure,
};

struct FastFailoverResetGuard {
    prev: bool,
}

impl Drop for FastFailoverResetGuard {
    fn drop(&mut self) {
        let prev = self.prev;
        let restored = crate::remote_transport::live_stream::set_fast_local_failover_active(prev);
        tracing::trace!(restored, "restored fast_local_failover thread-local flag");
    }
}

struct FastLocalFailoverFuture<F: ?Sized> {
    inner: Pin<Box<F>>,
    enabled: bool,
}

impl<F: Future + ?Sized> Future for FastLocalFailoverFuture<F> {
    type Output = F::Output;

    fn poll(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        if !self.enabled {
            return self.inner.as_mut().poll(cx);
        }
        let prev = crate::remote_transport::live_stream::set_fast_local_failover_active(true);
        let reset_guard = FastFailoverResetGuard { prev };
        let res = self.inner.as_mut().poll(cx);
        drop(reset_guard);
        res
    }
}

struct FailoverGenerationHandle {
    primary: Box<dyn GenerationHandle>,
    primary_model_id: String,
    fallback_backend: Arc<dyn InferenceBackend>,
    fallback_handle: Option<Box<dyn GenerationHandle>>,
    original_req: GenerateRequest,
    yielded_any: bool,
    router_state: Arc<RwLock<RemoteConnectionState>>,
    router_history: Arc<Mutex<Vec<RemoteConnectionState>>>,
    quota_exhausted_models: Arc<RwLock<std::collections::BTreeSet<String>>>,
    remote_subagent: Option<Arc<RemoteHttpBackend>>,
}

impl std::fmt::Debug for FailoverGenerationHandle {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FailoverGenerationHandle")
            .field("yielded_any", &self.yielded_any)
            .finish_non_exhaustive()
    }
}

impl GenerationHandle for FailoverGenerationHandle {
    fn next_event(&mut self) -> NextEventFuture<'_> {
        Box::pin(async move {
            if let Some(ref mut fb) = self.fallback_handle {
                return fb.next_event().await;
            }
            let next = self.primary.next_event().await;
            match next {
                Some(TokenEvent::Error(ref err_msg))
                    if !self.yielded_any && is_quota_or_offline_failure(err_msg) =>
                {
                    if classify_remote_error(None, err_msg, None, 0).is_quota_exhausted()
                        && !self.primary_model_id.is_empty()
                    {
                        self.quota_exhausted_models
                            .write()
                            .unwrap_or_else(crate::db_recovery::recover_poisoned_lock)
                            .insert(self.primary_model_id.to_ascii_lowercase());
                    }
                    let state = RemoteConnectionState::FellBackToLocal {
                        reason: err_msg.clone(),
                    };
                    {
                        let mut guard = self
                            .router_state
                            .write()
                            .unwrap_or_else(crate::db_recovery::recover_poisoned_lock);
                        *guard = state.clone();
                    }
                    {
                        let mut hist = self
                            .router_history
                            .lock()
                            .unwrap_or_else(crate::db_recovery::recover_poisoned_lock);
                        if hist.last() != Some(&state) {
                            hist.push(state.clone());
                        }
                    }
                    if let Some(ref remote) = self.remote_subagent {
                        remote.record_connection_state(state);
                    }
                    match self
                        .fallback_backend
                        .generate(self.original_req.clone())
                        .await
                    {
                        Ok(mut fb_handle) => {
                            let first_fb = fb_handle.next_event().await;
                            self.fallback_handle = Some(fb_handle);
                            first_fb
                        }
                        Err(fb_err) => Some(TokenEvent::Error(fb_err)),
                    }
                }
                Some(ev) => {
                    if matches!(ev, TokenEvent::Content(_) | TokenEvent::Reasoning(_)) {
                        if !self.yielded_any && !self.primary_model_id.is_empty() {
                            self.quota_exhausted_models
                                .write()
                                .unwrap_or_else(crate::db_recovery::recover_poisoned_lock)
                                .remove(&self.primary_model_id.to_ascii_lowercase());
                        }
                        self.yielded_any = true;
                    }
                    Some(ev)
                }
                None => None,
            }
        })
    }

    fn abort(&mut self) {
        self.primary.abort();
        if let Some(ref mut fb) = self.fallback_handle {
            fb.abort();
        }
    }
}

fn intern_model_id(model_id: &str) -> &'static str {
    static INTERNED_MODEL_IDS: std::sync::OnceLock<Mutex<Vec<&'static str>>> =
        std::sync::OnceLock::new();
    if model_id.is_empty() {
        return "";
    }
    let pool = INTERNED_MODEL_IDS.get_or_init(|| Mutex::new(Vec::new()));
    let mut guard = pool
        .lock()
        .unwrap_or_else(crate::db_recovery::recover_poisoned_lock);
    for &existing in guard.iter() {
        if existing == model_id {
            return existing;
        }
    }
    let leaked: &'static str = Box::leak(model_id.to_owned().into_boxed_str());
    guard.push(leaked);
    leaked
}

impl InferenceBackend for BackendRouter {
    fn caps(&self) -> &BackendCaps {
        *self
            .leaked_caps
            .read()
            .unwrap_or_else(crate::db_recovery::recover_poisoned_lock)
    }

    fn default_sampling(&self) -> Option<flm_agent::ModelDefaultSampling> {
        self.active
            .read()
            .unwrap_or_else(crate::db_recovery::recover_poisoned_lock)
            .default_sampling()
    }

    fn default_thinking_enabled(&self) -> bool {
        self.active
            .read()
            .unwrap_or_else(crate::db_recovery::recover_poisoned_lock)
            .default_thinking_enabled()
    }

    fn streams_weights_from_storage(&self) -> Option<bool> {
        self.active
            .read()
            .unwrap_or_else(crate::db_recovery::recover_poisoned_lock)
            .streams_weights_from_storage()
    }

    fn preserves_historical_reasoning(&self) -> bool {
        self.active
            .read()
            .unwrap_or_else(crate::db_recovery::recover_poisoned_lock)
            .preserves_historical_reasoning()
    }

    fn parser_dialect(&self) -> flm_agent::ParserDialect {
        self.active
            .read()
            .unwrap_or_else(crate::db_recovery::recover_poisoned_lock)
            .parser_dialect()
    }

    fn prompt_prefills_open_think(&self, enable_thinking: bool) -> bool {
        self.active
            .read()
            .unwrap_or_else(crate::db_recovery::recover_poisoned_lock)
            .prompt_prefills_open_think(enable_thinking)
    }

    fn model_id(&self) -> &str {
        let active = self
            .active
            .read()
            .unwrap_or_else(crate::db_recovery::recover_poisoned_lock);
        intern_model_id(active.model_id())
    }

    fn count_tokens(&self, text: &str) -> Option<flm_agent::TokenCount> {
        self.active
            .read()
            .unwrap_or_else(crate::db_recovery::recover_poisoned_lock)
            .count_tokens(text)
    }

    fn tokenize(&self, text: &str) -> Vec<u32> {
        self.active
            .read()
            .unwrap_or_else(crate::db_recovery::recover_poisoned_lock)
            .tokenize(text)
    }

    fn embed(&self, text: &str) -> Result<Vec<f64>, flm_agent::backend::AgentError> {
        self.active
            .read()
            .unwrap_or_else(crate::db_recovery::recover_poisoned_lock)
            .embed(text)
    }

    fn available_models(&self) -> Vec<serde_json::Value> {
        self.active
            .read()
            .unwrap_or_else(crate::db_recovery::recover_poisoned_lock)
            .available_models()
    }

    fn generate(&self, req: GenerateRequest) -> GenerateFuture<'_> {
        let backend = self
            .active
            .read()
            .unwrap_or_else(crate::db_recovery::recover_poisoned_lock)
            .clone();
        let policy = self.failover_policy();
        let local_fallback = self
            .local_fallback
            .read()
            .unwrap_or_else(crate::db_recovery::recover_poisoned_lock)
            .clone();
        let router_state = Arc::clone(&self.connection_state);
        let router_history = Arc::clone(&self.connection_state_history);
        let quota_exhausted_models = Arc::clone(&self.quota_exhausted_models);
        let remote_subagent = self.remote_subagent_backend();
        let primary_model_id = if backend.caps().execution_path == ExecutionPath::Remote {
            backend.model_id().trim().to_owned()
        } else {
            String::new()
        };
        let fast_failover_enabled =
            policy == FailoverPolicy::FallbackToLocalOnQuotaOrOffline && local_fallback.is_some();

        Box::pin(async move {
            let gen_fut = FastLocalFailoverFuture {
                inner: backend.generate(req.clone()),
                enabled: fast_failover_enabled,
            };
            match gen_fut.await {
                Ok(handle) => {
                    if policy == FailoverPolicy::FallbackToLocalOnQuotaOrOffline
                        && let Some(fb) = local_fallback
                    {
                        let wrapped: Box<dyn GenerationHandle> =
                            Box::new(FailoverGenerationHandle {
                                primary: handle,
                                primary_model_id,
                                fallback_backend: fb,
                                fallback_handle: None,
                                original_req: req,
                                yielded_any: false,
                                router_state,
                                router_history,
                                quota_exhausted_models,
                                remote_subagent,
                            });
                        return Ok(wrapped);
                    }
                    Ok(handle)
                }
                Err(err_str) => {
                    if !primary_model_id.is_empty()
                        && classify_remote_error(None, &err_str, None, 0).is_quota_exhausted()
                    {
                        quota_exhausted_models
                            .write()
                            .unwrap_or_else(crate::db_recovery::recover_poisoned_lock)
                            .insert(primary_model_id.to_ascii_lowercase());
                    }
                    if policy == FailoverPolicy::FallbackToLocalOnQuotaOrOffline
                        && is_quota_or_offline_failure(&err_str)
                        && let Some(fb) = local_fallback
                    {
                        let state = RemoteConnectionState::FellBackToLocal {
                            reason: err_str.clone(),
                        };
                        {
                            let mut guard = router_state
                                .write()
                                .unwrap_or_else(crate::db_recovery::recover_poisoned_lock);
                            *guard = state.clone();
                        }
                        {
                            let mut hist = router_history
                                .lock()
                                .unwrap_or_else(crate::db_recovery::recover_poisoned_lock);
                            if hist.last() != Some(&state) {
                                hist.push(state.clone());
                            }
                        }
                        if let Some(ref remote) = remote_subagent {
                            remote.record_connection_state(state);
                        }
                        return fb.generate(req).await;
                    }
                    Err(err_str)
                }
            }
        })
    }

    fn create_yield_handler(&self, session_id: &SessionId) -> Option<Arc<dyn YieldHandler>> {
        self.active
            .read()
            .unwrap_or_else(crate::db_recovery::recover_poisoned_lock)
            .create_yield_handler(session_id)
    }

    fn snapshot_anchor(&self, session_id: &SessionId) -> Option<PrefixAnchor> {
        self.active
            .read()
            .unwrap_or_else(crate::db_recovery::recover_poisoned_lock)
            .snapshot_anchor(session_id)
    }

    fn fork_session_prefix(&self, parent: &SessionId, child: &SessionId) -> bool {
        let active = self
            .active
            .read()
            .unwrap_or_else(crate::db_recovery::recover_poisoned_lock)
            .clone();
        #[cfg(not(all(not(target_arch = "wasm32"), feature = "local-inference")))]
        {
            active.fork_session_prefix(parent, child)
        }
        #[cfg(all(not(target_arch = "wasm32"), feature = "local-inference"))]
        {
            if active.fork_session_prefix(parent, child) {
                return true;
            }
            let reg_opt = self
                .session_registry
                .read()
                .unwrap_or_else(crate::db_recovery::recover_poisoned_lock)
                .clone();
            if let Some(reg) = reg_opt {
                let p = flm_runtime::SessionId::new(parent.as_str());
                let c = flm_runtime::SessionId::new(child.as_str());
                let mut guard = reg
                    .lock()
                    .unwrap_or_else(crate::db_recovery::recover_poisoned_lock);
                return guard.fork_session_prefix(&p, &c);
            }
            false
        }
    }

    fn release_post_batch_resources(&self) {
        let active = self
            .active
            .read()
            .unwrap_or_else(crate::db_recovery::recover_poisoned_lock)
            .clone();
        active.release_post_batch_resources();
        let fallback = self
            .local_fallback
            .read()
            .unwrap_or_else(crate::db_recovery::recover_poisoned_lock)
            .clone();
        if let Some(fb) = fallback {
            fb.release_post_batch_resources();
        }
    }

    fn measured_throughput(&self) -> Option<(f32, f32)> {
        self.active
            .read()
            .unwrap_or_else(crate::db_recovery::recover_poisoned_lock)
            .measured_throughput()
    }
}

/// Deterministic mock inference backend for testing and simulation.
#[derive(Debug)]
pub struct MockBackend {
    caps: BackendCaps,
    responses: Mutex<Vec<String>>,
    failure_error: Option<String>,
    #[cfg(all(not(target_arch = "wasm32"), feature = "local-inference"))]
    session_registry: Option<Arc<Mutex<flm_runtime::SessionRegistry>>>,
}

impl MockBackend {
    /// Creates a mock backend returning the given sequence of text responses.
    #[must_use]
    pub fn new(responses: Vec<String>, max_context: usize) -> Self {
        Self {
            caps: BackendCaps {
                supports_reasoning: false,
                supports_tools: true,
                max_context_length: flm_agent::types::TokenCount::new(
                    match u32::try_from(max_context).as_ref() {
                        Ok(&val) => val,
                        Err(_overflow) => u32::MAX,
                    },
                ),
                execution_path: ExecutionPath::Mock,
            },
            responses: Mutex::new(responses),
            failure_error: None,
            #[cfg(all(not(target_arch = "wasm32"), feature = "local-inference"))]
            session_registry: None,
        }
    }

    /// Creates a mock backend whose [`InferenceBackend::generate`] always fails with `error_msg`.
    #[must_use]
    pub fn failing(error_msg: impl Into<String>) -> Self {
        let mut backend = Self::new(Vec::new(), 8192);
        backend.failure_error = Some(error_msg.into());
        backend
    }

    /// Configures whether this mock backend advertises reasoning support (`L153.A.1`).
    #[must_use]
    pub const fn with_reasoning(mut self, supports_reasoning: bool) -> Self {
        self.caps.supports_reasoning = supports_reasoning;
        self
    }

    /// Attaches an optional [`flm_runtime::SessionRegistry`] for prefix-fork tracking (`L83.B.5`).
    #[cfg(all(not(target_arch = "wasm32"), feature = "local-inference"))]
    #[must_use]
    pub fn with_session_registry(
        mut self,
        registry: Arc<Mutex<flm_runtime::SessionRegistry>>,
    ) -> Self {
        self.session_registry = Some(registry);
        self
    }
}

impl InferenceBackend for MockBackend {
    fn caps(&self) -> &BackendCaps {
        &self.caps
    }

    fn generate(&self, _req: GenerateRequest) -> GenerateFuture<'_> {
        if let Some(ref err_msg) = self.failure_error {
            let msg = err_msg.clone();
            return Box::pin(async move { Err(msg) });
        }
        let mut guard = self
            .responses
            .lock()
            .unwrap_or_else(crate::db_recovery::recover_poisoned_lock);
        let text = if guard.is_empty() {
            "ok".to_owned()
        } else {
            guard.remove(0)
        };
        drop(guard);
        Box::pin(async move {
            let handle: Box<dyn GenerationHandle> = Box::new(SimpleMockGenHandle {
                event: Some(TokenEvent::Content(text)),
                finished: false,
            });
            Ok(handle)
        })
    }

    fn fork_session_prefix(&self, parent: &SessionId, child: &SessionId) -> bool {
        #[cfg(all(not(target_arch = "wasm32"), feature = "local-inference"))]
        if let Some(ref reg) = self.session_registry {
            let p = flm_runtime::SessionId::new(parent.as_str());
            let c = flm_runtime::SessionId::new(child.as_str());
            let mut guard = reg
                .lock()
                .unwrap_or_else(crate::db_recovery::recover_poisoned_lock);
            return guard.fork_session_prefix(&p, &c);
        }
        #[cfg(not(all(not(target_arch = "wasm32"), feature = "local-inference")))]
        tracing::trace!(
            parent = parent.as_str(),
            child = child.as_str(),
            caps_ctx = self.caps.max_context_length.get(),
            "MockBackend::fork_session_prefix without local-inference returns false"
        );
        false
    }
}

#[derive(Debug)]
struct SimpleMockGenHandle {
    event: Option<TokenEvent>,
    finished: bool,
}

impl GenerationHandle for SimpleMockGenHandle {
    fn next_event(&mut self) -> NextEventFuture<'_> {
        Box::pin(async move {
            if let Some(c) = self.event.take() {
                Some(c)
            } else if !self.finished {
                self.finished = true;
                Some(TokenEvent::Finish)
            } else {
                None
            }
        })
    }

    fn abort(&mut self) {
        self.event = None;
        self.finished = true;
    }
}

#[cfg(test)]
mod tests {
    use std::sync::{Arc, Mutex};

    use flm_agent::{
        BackendCaps, ExecutionPath, FnYieldHandler, GenerateFuture, GenerateRequest,
        InferenceBackend, TokenCount, YieldHandler,
        backend::{GenerationHandle, TokenEvent},
        types::SessionId,
    };

    use super::{BackendRouter, MockBackend, SimpleMockGenHandle};
    use crate::backend::BackendTarget;

    #[derive(Debug)]
    struct ThroughputMockBackend {
        caps: BackendCaps,
        model_id: String,
        throughput: Mutex<Option<(f32, f32)>>,
    }

    impl ThroughputMockBackend {
        fn new(model_id: &str, initial: Option<(f32, f32)>) -> Arc<Self> {
            Arc::new(Self {
                caps: BackendCaps {
                    supports_reasoning: false,
                    supports_tools: true,
                    max_context_length: TokenCount::new(16_384),
                    execution_path: ExecutionPath::GpuVulkan,
                },
                model_id: model_id.to_owned(),
                throughput: Mutex::new(initial),
            })
        }

        fn set_throughput(&self, value: Option<(f32, f32)>) {
            *self
                .throughput
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner) = value;
        }
    }

    impl InferenceBackend for ThroughputMockBackend {
        fn caps(&self) -> &BackendCaps {
            &self.caps
        }

        fn model_id(&self) -> &str {
            &self.model_id
        }

        fn generate(&self, _req: GenerateRequest) -> GenerateFuture<'_> {
            Box::pin(async move {
                let handle: Box<dyn GenerationHandle> = Box::new(SimpleMockGenHandle {
                    event: Some(TokenEvent::Finish),
                    finished: true,
                });
                Ok(handle)
            })
        }

        fn create_yield_handler(&self, _session_id: &SessionId) -> Option<Arc<dyn YieldHandler>> {
            Some(Arc::new(FnYieldHandler::new(|yielded| {
                tracing::trace!(?yielded, "throughput mock backend yield");
            })))
        }

        fn measured_throughput(&self) -> Option<(f32, f32)> {
            *self
                .throughput
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn global_swap_test_lock() -> &'static tokio::sync::Mutex<()> {
        static LOCK: std::sync::OnceLock<tokio::sync::Mutex<()>> = std::sync::OnceLock::new();
        LOCK.get_or_init(|| tokio::sync::Mutex::new(()))
    }

    #[test]
    fn backend_router_forwards_live_measured_throughput() {
        #[cfg(not(target_arch = "wasm32"))]
        let _guard = global_swap_test_lock().blocking_lock();

        let primary = ThroughputMockBackend::new("local-primary", Some((420.5, 88.25)));
        let primary_clone = Arc::clone(&primary);
        let primary_dyn: Arc<dyn InferenceBackend> = primary_clone;
        let router = BackendRouter::new(primary_dyn);

        assert_eq!(router.measured_throughput(), Some((420.5, 88.25)));

        primary.set_throughput(Some((512.0, 96.5)));
        assert_eq!(router.measured_throughput(), Some((512.0, 96.5)));

        let secondary = ThroughputMockBackend::new("local-secondary", Some((1_280.0, 142.0)));
        let secondary_dyn: Arc<dyn InferenceBackend> = secondary;
        router
            .switch_backend(BackendTarget::Local(secondary_dyn))
            .expect("switch to secondary");
        assert_eq!(router.measured_throughput(), Some((1_280.0, 142.0)));

        let unmeasured = Arc::new(MockBackend::new(vec!["ok".to_owned()], 8_192));
        router
            .switch_backend(BackendTarget::Local(unmeasured))
            .expect("switch to unmeasured mock");
        assert_eq!(router.measured_throughput(), None);
    }

    #[cfg(all(not(target_arch = "wasm32"), feature = "local-inference"))]
    #[tokio::test]
    async fn backend_router_clears_triage_prefix_cache_on_model_swap() {
        let _guard = global_swap_test_lock().lock().await;
        let cache = crate::turn::tier_router::global_triage_prefix_cache();
        cache.clear();

        let model_a = ThroughputMockBackend::new("local-triage-a", Some((600.0, 110.0)));
        let dyn_a: Arc<dyn InferenceBackend> = model_a;
        let router = BackendRouter::new(Arc::clone(&dyn_a));

        let prepared = cache
            .prepare_call_session(&dyn_a, "local-triage-a", "aligned-system-zone0")
            .await;
        assert!(prepared.warmed_now);
        assert!(cache.contains("local-triage-a", &prepared.zone0_hash16));

        // Idempotent re-select of the exact same backend keeps the warm cache intact.
        router
            .switch_backend(BackendTarget::Local(Arc::clone(&dyn_a)))
            .expect("idempotent switch");
        assert!(cache.contains("local-triage-a", &prepared.zone0_hash16));

        // Swapping to a distinct backend instance invalidates stale triage Zone 0 entries.
        let model_b = ThroughputMockBackend::new("local-triage-b", Some((200.0, 40.0)));
        let dyn_b: Arc<dyn InferenceBackend> = model_b;
        router
            .switch_backend(BackendTarget::Local(Arc::clone(&dyn_b)))
            .expect("swap to model_b");
        assert!(cache.is_empty());

        let prepared_b = cache
            .prepare_call_session(&dyn_b, "local-triage-b", "aligned-system-zone0")
            .await;
        assert!(prepared_b.warmed_now);
        assert!(cache.contains("local-triage-b", &prepared_b.zone0_hash16));

        // Clearing all local backends also wipes cached triage Zone 0 state.
        router
            .clear_local_backends(Arc::new(MockBackend::new(vec!["ok".to_owned()], 8_192)))
            .expect("clear local backends");
        assert!(cache.is_empty());
    }
}
