//! Multi-model on-device serving backend (`MultiModelSwitcherBackend`).
//!
//! Provides strict LRU eviction-before-load memory budgeting and per-slot active request leases
//! (`--extra-model`, `--max-loaded-models`, `Track L208.B`, `P0-6`).
//!
//! Enables a single `flm serve` instance (including on 12 GB Android devices with default
//! `--max-loaded-models 1`) to register multiple heterogeneous models, list ALL of them with
//! capability metadata on `GET /v1/models`, route `/v1/chat/completions` & `/v1/completions` by
//! `"model": "<id>"`, drain active in-flight leases on victim models before eviction (returning
//! HTTP `503 Service Unavailable` on bounded timeout rather than running out of memory or
//! deadlocking), and drop evicted resident backends BEFORE loading the newly requested model.

#![forbid(unsafe_code)]

use std::{
    collections::VecDeque,
    fmt,
    future::Future,
    path::{Path, PathBuf},
    pin::Pin,
    sync::{
        Arc, Condvar, Mutex,
        atomic::{AtomicU64, AtomicUsize, Ordering},
    },
    time::{Duration, Instant},
};

use flm_common::GenerationConfig;
use serde::{Deserialize, Serialize};

use crate::{
    api::dto::{HostedModelSummary, ModelCapabilitiesDto},
    backend::{
        ChatTemplateStyle, ChatTemplateStyleError, InferenceBackend, ModelDescriptor,
        PrefillTurnSlotPermit, SessionTurnCheckpointPolicy, StreamGenerationOptions,
    },
    error::ApiError,
};

/// Default maximum simultaneously resident models on Android (`1`, preventing multi-model OOM).
pub const DEFAULT_MAX_LOADED_MODELS_ANDROID: usize = 1;
/// Default maximum simultaneously resident models on desktop (`2`).
pub const DEFAULT_MAX_LOADED_MODELS_DESKTOP: usize = 2;
/// Default bounded wait for active in-flight leases on an LRU eviction victim before returning `503`.
pub const DEFAULT_EVICTION_WAIT_TIMEOUT: Duration = Duration::from_secs(30);

/// Platform default for `--max-loaded-models` (`1` on Android, `2` on desktop).
#[must_use]
pub const fn default_max_loaded_models() -> usize {
    if cfg!(target_os = "android") {
        DEFAULT_MAX_LOADED_MODELS_ANDROID
    } else {
        DEFAULT_MAX_LOADED_MODELS_DESKTOP
    }
}

/// Static registration record for one locally hosted model in [`MultiModelSwitcherBackend`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RegisteredLocalModel {
    /// Model identifier exposed in `GET /v1/models` and matched by `"model": "<id>"`.
    pub model_id: String,
    /// Local filesystem directory or checkpoint file path.
    pub path: PathBuf,
    /// Advertised capability metadata (vision, audio, video, tools, thinking, family).
    pub capabilities: ModelCapabilitiesDto,
}

impl RegisteredLocalModel {
    /// Create a new [`RegisteredLocalModel`] with explicit capability metadata.
    #[must_use]
    pub fn new(
        model_id: impl Into<String>,
        path: impl Into<PathBuf>,
        capabilities: ModelCapabilitiesDto,
    ) -> Self {
        Self {
            model_id: model_id.into(),
            path: path.into(),
            capabilities,
        }
    }

    /// Derive a canonical model slug from a filesystem path (`file_name` without extension if file).
    #[must_use]
    pub fn model_id_from_path(path: &Path) -> String {
        let stem = if path.is_file() {
            path.file_stem()
        } else {
            path.file_name()
        };
        stem.and_then(|s| s.to_str())
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or("local-model")
            .to_owned()
    }
}

/// Factory callback loading a registered local model on demand.
pub type MultiModelLoaderFn =
    Arc<dyn Fn(&RegisteredLocalModel) -> Result<Arc<dyn InferenceBackend>, String> + Send + Sync>;

#[derive(Debug, Default)]
struct SlotLeaseCounter {
    active: AtomicUsize,
    mu: Mutex<()>,
    cvar: Condvar,
}

impl SlotLeaseCounter {
    fn acquire(self: &Arc<Self>) -> ActiveModelLease {
        self.active.fetch_add(1, Ordering::AcqRel);
        ActiveModelLease {
            counter: Arc::clone(self),
        }
    }

    fn wait_until_zero(&self, timeout: Duration) -> bool {
        if self.active.load(Ordering::Acquire) == 0 {
            return true;
        }
        let deadline = Instant::now() + timeout;
        let mut guard = self.mu.lock().unwrap_or_else(|poisoned| {
            tracing::warn!(error = %poisoned, "SlotLeaseCounter mutex poisoned; recovering");
            poisoned.into_inner()
        });
        while self.active.load(Ordering::Acquire) > 0 {
            let now = Instant::now();
            if now >= deadline {
                drop(guard);
                return false;
            }
            let remaining = deadline.saturating_duration_since(now);
            guard = match self.cvar.wait_timeout(guard, remaining) {
                Ok((g, _res)) => g,
                Err(poisoned) => {
                    tracing::warn!(error = %poisoned, "SlotLeaseCounter condvar poisoned; recovering");
                    poisoned.into_inner().0
                }
            };
        }
        drop(guard);
        true
    }
}

/// RAII lease keeping a resident model pinned in memory for the full lifetime of an in-flight
/// request (prefill, non-streaming decode, or SSE streaming) (`P0-6`).
#[derive(Debug)]
struct ActiveModelLease {
    counter: Arc<SlotLeaseCounter>,
}

impl Drop for ActiveModelLease {
    fn drop(&mut self) {
        let prev = self.counter.active.fetch_sub(1, Ordering::AcqRel);
        if prev == 1 {
            let guard = self.counter.mu.lock().unwrap_or_else(|poisoned| {
                tracing::warn!(error = %poisoned, "SlotLeaseCounter mutex poisoned on drop");
                poisoned.into_inner()
            });
            self.counter.cvar.notify_all();
            drop(guard);
        }
    }
}

/// Transparent [`InferenceBackend`] wrapper pairing a resolved backend handle with its
/// [`ActiveModelLease`] so victim eviction strictly waits until every active request completes.
#[derive(Debug)]
struct LeasedInferenceBackend {
    inner: Arc<dyn InferenceBackend>,
    _lease: ActiveModelLease,
}

impl InferenceBackend for LeasedInferenceBackend {
    fn model_name(&self) -> &str {
        self.inner.model_name()
    }

    fn hosted_model_entries(&self) -> Vec<HostedModelSummary> {
        self.inner.hosted_model_entries()
    }

    fn multimodal_config_tokens(
        &self,
    ) -> Option<crate::api::multimodal_plan::MultimodalConfigTokens> {
        self.inner.multimodal_config_tokens()
    }

    fn chat_template_style(&self) -> Result<ChatTemplateStyle, ChatTemplateStyleError> {
        self.inner.chat_template_style()
    }

    fn model_descriptor(&self) -> ModelDescriptor {
        self.inner.model_descriptor()
    }

    fn tokenizer(&self) -> Option<Arc<dyn flm_tokenizer::Tokenizer>> {
        self.inner.tokenizer()
    }

    fn encode(&self, prompt: &str, add_special: bool) -> Result<Vec<u32>, String> {
        self.inner.encode(prompt, add_special)
    }

    fn encode_with_options(
        &self,
        prompt: &str,
        options: flm_tokenizer::EncodeOptions,
    ) -> Result<Vec<u32>, String> {
        self.inner.encode_with_options(prompt, options)
    }

    fn decode(&self, tokens: &[u32]) -> Result<String, String> {
        self.inner.decode(tokens)
    }

    fn default_gen_config(&self) -> GenerationConfig {
        self.inner.default_gen_config()
    }

    fn generate_stream(
        &self,
        prompt: &str,
        config: Option<&GenerationConfig>,
        max_tokens: Option<usize>,
        seed: Option<u64>,
        greedy: bool,
        callback: &mut dyn FnMut(&str, u32) -> Result<bool, String>,
    ) -> Result<String, String> {
        self.inner
            .generate_stream(prompt, config, max_tokens, seed, greedy, callback)
    }

    fn generate_stream_with_plan(
        &self,
        prompt: &str,
        opts: &StreamGenerationOptions<'_>,
        callback: &mut dyn FnMut(&str, u32) -> Result<bool, String>,
    ) -> Result<String, String> {
        self.inner.generate_stream_with_plan(prompt, opts, callback)
    }

    fn generate_stream_with_tools(
        &self,
        prompt: &str,
        opts: &StreamGenerationOptions<'_>,
        callback: &mut dyn FnMut(&str, u32) -> Result<bool, String>,
    ) -> Result<String, String> {
        self.inner
            .generate_stream_with_tools(prompt, opts, callback)
    }

    fn max_context_length(&self) -> Option<usize> {
        self.inner.max_context_length()
    }

    fn embed(&self, tokens: &[u32], dims: usize) -> Result<Vec<f32>, String> {
        self.inner.embed(tokens, dims)
    }

    fn is_encoder(&self) -> bool {
        self.inner.is_encoder()
    }

    fn score_cross_encoder(&self, pair_tokens: &[u32]) -> Result<Option<f32>, String> {
        self.inner.score_cross_encoder(pair_tokens)
    }

    fn adapter_name(&self) -> String {
        self.inner.adapter_name()
    }

    fn platform(&self) -> crate::api::tool_dto::Platform {
        self.inner.platform()
    }

    fn execution_path(&self) -> &'static str {
        self.inner.execution_path()
    }

    fn unified_memory(&self) -> bool {
        self.inner.unified_memory()
    }

    fn has_constrained_decoding(&self) -> bool {
        self.inner.has_constrained_decoding()
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn lora_manager(&self) -> Option<Arc<flm_runtime::lora::AdapterHotSwapManager>> {
        self.inner.lora_manager()
    }

    fn record_cached_prefix_tokens(&self, session_id: Option<&str>, count: usize) {
        self.inner.record_cached_prefix_tokens(session_id, count);
    }

    fn last_cached_prefix_tokens(&self, session_id: Option<&str>) -> Option<usize> {
        self.inner.last_cached_prefix_tokens(session_id)
    }

    fn prepare_session_turn(
        &self,
        session_id: Option<&str>,
        tenant_id: Option<&str>,
        prompt: &str,
    ) -> Result<Option<usize>, ApiError> {
        self.inner
            .prepare_session_turn(session_id, tenant_id, prompt)
    }

    fn prepare_session_turn_with_policy(
        &self,
        session_id: Option<&str>,
        tenant_id: Option<&str>,
        prompt: &str,
        checkpoint_policy: SessionTurnCheckpointPolicy,
    ) -> Result<Option<usize>, ApiError> {
        self.inner.prepare_session_turn_with_policy(
            session_id,
            tenant_id,
            prompt,
            checkpoint_policy,
        )
    }

    fn enter_prefill_slot<'a>(
        &'a self,
        session_id: Option<&'a str>,
        priority: Option<&'a str>,
    ) -> Pin<Box<dyn Future<Output = ()> + Send + 'a>> {
        self.inner.enter_prefill_slot(session_id, priority)
    }

    fn acquire_prefill_slot<'a>(
        &'a self,
        session_id: Option<&'a str>,
        priority: Option<&'a str>,
    ) -> Pin<Box<dyn Future<Output = PrefillTurnSlotPermit> + Send + 'a>> {
        self.inner.acquire_prefill_slot(session_id, priority)
    }

    fn queue_depth(&self) -> usize {
        self.inner.queue_depth()
    }

    fn cache_reuse_min_tokens(&self) -> usize {
        self.inner.cache_reuse_min_tokens()
    }

    fn set_cache_reuse_min_tokens(&self, min_tokens: usize) {
        self.inner.set_cache_reuse_min_tokens(min_tokens);
    }

    fn apply_serve_session_limits(&self, max_sessions: usize, session_idle_ttl: Duration) {
        self.inner
            .apply_serve_session_limits(max_sessions, session_idle_ttl);
    }
}

struct LoadedResidentEntry {
    model_id: String,
    backend: Arc<dyn InferenceBackend>,
    leases: Arc<SlotLeaseCounter>,
}

struct SwitcherInner {
    /// Ordered from least-recently-used (`front`) to most-recently-used (`back`).
    loaded_lru: VecDeque<LoadedResidentEntry>,
    active_model_id: String,
    evicted_history: Vec<String>,
}

/// Multi-model serving backend multiplexing a primary model plus `--extra-model` registrations
/// behind a strict LRU residency cap (`max_loaded_models`) and active in-flight request leases.
pub struct MultiModelSwitcherBackend {
    primary_model_id: String,
    primary_template_style: Result<ChatTemplateStyle, ChatTemplateStyleError>,
    primary_descriptor: ModelDescriptor,
    registry: Vec<RegisteredLocalModel>,
    max_loaded_models: usize,
    eviction_wait_timeout: Duration,
    loader: MultiModelLoaderFn,
    /// Serializes eviction + cold model loading so two concurrent requests never double-load or
    /// violate `max_loaded_models`.
    switch_mutex: Mutex<()>,
    inner: Mutex<SwitcherInner>,
    evictions_total: AtomicU64,
    loads_total: AtomicU64,
}

impl fmt::Debug for MultiModelSwitcherBackend {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MultiModelSwitcherBackend")
            .field("primary_model_id", &self.primary_model_id)
            .field("registered_count", &self.registry.len())
            .field("max_loaded_models", &self.max_loaded_models)
            .field("eviction_wait_timeout", &self.eviction_wait_timeout)
            .field(
                "evictions_total",
                &self.evictions_total.load(Ordering::Relaxed),
            )
            .field("loads_total", &self.loads_total.load(Ordering::Relaxed))
            .finish_non_exhaustive()
    }
}

impl MultiModelSwitcherBackend {
    /// Construct a [`MultiModelSwitcherBackend`] starting with `primary_backend` already resident
    /// and additional cold-registered `extra_models` loaded lazily on request.
    ///
    /// # Errors
    /// Returns an error string if `max_loaded_models == 0`.
    pub fn new(
        primary_entry: RegisteredLocalModel,
        primary_backend: Arc<dyn InferenceBackend>,
        extra_models: Vec<RegisteredLocalModel>,
        max_loaded_models: usize,
        loader: MultiModelLoaderFn,
    ) -> Result<Self, String> {
        if max_loaded_models == 0 {
            return Err("max_loaded_models must be >= 1".to_owned());
        }
        let primary_model_id = primary_entry.model_id.clone();
        let primary_template_style = primary_backend.chat_template_style();
        let primary_descriptor = primary_backend.model_descriptor();
        let mut registry = Vec::with_capacity(extra_models.len().saturating_add(1));
        registry.push(primary_entry);
        for extra in extra_models {
            if !registry
                .iter()
                .any(|existing| existing.model_id.eq_ignore_ascii_case(&extra.model_id))
            {
                registry.push(extra);
            }
        }
        let mut loaded_lru = VecDeque::with_capacity(max_loaded_models);
        loaded_lru.push_back(LoadedResidentEntry {
            model_id: primary_model_id.clone(),
            backend: primary_backend,
            leases: Arc::new(SlotLeaseCounter::default()),
        });
        Ok(Self {
            primary_model_id: primary_model_id.clone(),
            primary_template_style,
            primary_descriptor,
            registry,
            max_loaded_models,
            eviction_wait_timeout: DEFAULT_EVICTION_WAIT_TIMEOUT,
            loader,
            switch_mutex: Mutex::new(()),
            inner: Mutex::new(SwitcherInner {
                loaded_lru,
                active_model_id: primary_model_id,
                evicted_history: Vec::new(),
            }),
            evictions_total: AtomicU64::new(0),
            loads_total: AtomicU64::new(1),
        })
    }

    /// Override the bounded wait timeout for draining active leases on an eviction victim (`P0-6`).
    #[must_use]
    pub const fn with_eviction_wait_timeout(mut self, timeout: Duration) -> Self {
        self.eviction_wait_timeout = timeout;
        self
    }

    /// Return the configured `max_loaded_models` cap.
    #[must_use]
    pub const fn max_loaded_models(&self) -> usize {
        self.max_loaded_models
    }

    /// Return all currently resident model IDs in LRU order (oldest first, MRU last).
    #[must_use]
    pub fn loaded_model_ids(&self) -> Vec<String> {
        let guard = self.inner.lock().unwrap_or_else(|poisoned| {
            tracing::warn!(error = %poisoned, "MultiModelSwitcherBackend inner mutex poisoned");
            poisoned.into_inner()
        });
        guard
            .loaded_lru
            .iter()
            .map(|e| e.model_id.clone())
            .collect()
    }

    /// Return the history of evicted model IDs in eviction order.
    #[must_use]
    pub fn evicted_model_history(&self) -> Vec<String> {
        let guard = self.inner.lock().unwrap_or_else(|poisoned| {
            tracing::warn!(error = %poisoned, "MultiModelSwitcherBackend inner mutex poisoned");
            poisoned.into_inner()
        });
        guard.evicted_history.clone()
    }

    /// Return total number of LRU evictions performed.
    #[must_use]
    pub fn evictions_total(&self) -> u64 {
        self.evictions_total.load(Ordering::Acquire)
    }

    /// Return total number of model mounts performed (including initial primary mount).
    #[must_use]
    pub fn loads_total(&self) -> u64 {
        self.loads_total.load(Ordering::Acquire)
    }

    /// Borrow all registered local model entries.
    #[must_use]
    pub fn registered_models(&self) -> &[RegisteredLocalModel] {
        &self.registry
    }

    fn find_registered(&self, requested: Option<&str>) -> Option<&RegisteredLocalModel> {
        let trimmed = requested.map(str::trim).filter(|s| !s.is_empty());
        match trimmed {
            None => self.registry.first(),
            Some(sel) if sel.eq_ignore_ascii_case(flm_common::tiers::SELECTOR_AUTO) => {
                self.registry.first()
            }
            Some(sel) => self
                .registry
                .iter()
                .find(|entry| entry.model_id.eq_ignore_ascii_case(sel)),
        }
    }

    fn current_active_leased(&self) -> Option<Arc<dyn InferenceBackend>> {
        let guard = self.inner.lock().unwrap_or_else(|poisoned| {
            tracing::warn!(error = %poisoned, "MultiModelSwitcherBackend inner mutex poisoned");
            poisoned.into_inner()
        });
        let leased = guard.loaded_lru.back().map(|e| {
            let lease = e.leases.acquire();
            let wrapped: Arc<dyn InferenceBackend> = Arc::new(LeasedInferenceBackend {
                inner: Arc::clone(&e.backend),
                _lease: lease,
            });
            wrapped
        });
        drop(guard);
        leased
    }

    /// Resolve and (if cold) mount the requested model, draining active in-flight leases on any
    /// LRU victim and dropping evicted backends BEFORE invoking the cold loader (`P0-6`).
    ///
    /// # Errors
    /// Returns [`ApiError::NotFound`] for unknown model IDs, [`ApiError::ServiceUnavailable`]
    /// (`HTTP 503`) if an active victim lease fails to drain within `eviction_wait_timeout`, or
    /// [`ApiError::Internal`] if cold model loading fails.
    pub fn resolve_or_switch_model(
        &self,
        requested: Option<&str>,
    ) -> Result<Arc<dyn InferenceBackend>, ApiError> {
        let target = self.find_registered(requested).ok_or_else(|| {
            let label = requested.unwrap_or(&self.primary_model_id);
            ApiError::not_found(format!("{}: '{label}'", crate::names::MSG_MODEL_NOT_FOUND))
        })?;

        // Fast path: already resident — acquire lease and bump to MRU without taking switch_mutex.
        {
            let mut guard = self.inner.lock().unwrap_or_else(|poisoned| {
                tracing::warn!(error = %poisoned, "MultiModelSwitcherBackend inner mutex poisoned");
                poisoned.into_inner()
            });
            if let Some(pos) = guard
                .loaded_lru
                .iter()
                .position(|e| e.model_id.eq_ignore_ascii_case(&target.model_id))
                && let Some(entry) = guard.loaded_lru.remove(pos)
            {
                let lease = entry.leases.acquire();
                let backend: Arc<dyn InferenceBackend> = Arc::new(LeasedInferenceBackend {
                    inner: Arc::clone(&entry.backend),
                    _lease: lease,
                });
                guard.active_model_id.clone_from(&entry.model_id);
                guard.loaded_lru.push_back(entry);
                drop(guard);
                return Ok(backend);
            }
            drop(guard);
        }

        // Slow path: serialize eviction + lease draining + cold load.
        let _switch_guard = self.switch_mutex.lock().unwrap_or_else(|poisoned| {
            tracing::warn!(error = %poisoned, "MultiModelSwitcherBackend switch_mutex poisoned");
            poisoned.into_inner()
        });

        // Re-check after acquiring switch_mutex (another request may have just loaded it).
        let pending_evictions: Vec<LoadedResidentEntry> = {
            let mut guard = self.inner.lock().unwrap_or_else(|poisoned| {
                tracing::warn!(error = %poisoned, "MultiModelSwitcherBackend inner mutex poisoned");
                poisoned.into_inner()
            });
            if let Some(pos) = guard
                .loaded_lru
                .iter()
                .position(|e| e.model_id.eq_ignore_ascii_case(&target.model_id))
                && let Some(entry) = guard.loaded_lru.remove(pos)
            {
                let lease = entry.leases.acquire();
                let backend: Arc<dyn InferenceBackend> = Arc::new(LeasedInferenceBackend {
                    inner: Arc::clone(&entry.backend),
                    _lease: lease,
                });
                guard.active_model_id.clone_from(&entry.model_id);
                guard.loaded_lru.push_back(entry);
                drop(guard);
                return Ok(backend);
            }

            let mut victims = Vec::new();
            while guard.loaded_lru.len() >= self.max_loaded_models {
                if let Some(victim) = guard.loaded_lru.pop_front() {
                    victims.push(victim);
                } else {
                    break;
                }
            }
            drop(guard);
            victims
        };

        // Wait for every victim's active in-flight request leases to drain to 0 BEFORE dropping or
        // loading the incoming model. If any victim stays busy past the timeout, restore all
        // victims to `loaded_lru` and return HTTP 503 rather than OOMing or deadlocking.
        for victim in &pending_evictions {
            if !victim.leases.wait_until_zero(self.eviction_wait_timeout) {
                let busy_id = victim.model_id.clone();
                let mut guard = self.inner.lock().unwrap_or_else(|poisoned| {
                    tracing::warn!(error = %poisoned, "MultiModelSwitcherBackend inner mutex poisoned");
                    poisoned.into_inner()
                });
                for restored in pending_evictions.into_iter().rev() {
                    guard.loaded_lru.push_front(restored);
                }
                drop(guard);
                return Err(ApiError::service_unavailable(
                    format!(
                        "Model '{busy_id}' is still serving active requests; timed out waiting to switch to '{}' under max_loaded_models={}",
                        target.model_id, self.max_loaded_models
                    ),
                    Some(1),
                ));
            }
        }

        let evicted_any = !pending_evictions.is_empty();
        if evicted_any {
            let mut guard = self.inner.lock().unwrap_or_else(|poisoned| {
                tracing::warn!(error = %poisoned, "MultiModelSwitcherBackend inner mutex poisoned");
                poisoned.into_inner()
            });
            for victim in &pending_evictions {
                tracing::info!(
                    evicted_model = %victim.model_id,
                    incoming_model = %target.model_id,
                    max_loaded_models = self.max_loaded_models,
                    "Evicting drained LRU model before loading newly requested model"
                );
                guard.evicted_history.push(victim.model_id.clone());
                self.evictions_total.fetch_add(1, Ordering::AcqRel);
            }
            drop(guard);
        }

        // Explicitly drop drained victim backends BEFORE invoking loader so host/VRAM memory is
        // reclaimed prior to allocating the newly requested model.
        drop(pending_evictions);
        if evicted_any {
            flm_engine::prefill::clear_gemma4_prefill_batch_pool();
            flm_engine::decode::replay::reset_decode_replay_cache();
        }

        let newly_loaded = (self.loader)(target).map_err(|err| {
            ApiError::internal(
                format!("Failed loading model '{}': {err}", target.model_id),
                crate::names::ERROR_TYPE_SERVER,
            )
        })?;
        self.loads_total.fetch_add(1, Ordering::AcqRel);

        let slot_leases = Arc::new(SlotLeaseCounter::default());
        let caller_lease = slot_leases.acquire();
        let leased_backend: Arc<dyn InferenceBackend> = Arc::new(LeasedInferenceBackend {
            inner: Arc::clone(&newly_loaded),
            _lease: caller_lease,
        });
        {
            let mut guard = self.inner.lock().unwrap_or_else(|poisoned| {
                tracing::warn!(error = %poisoned, "MultiModelSwitcherBackend inner mutex poisoned");
                poisoned.into_inner()
            });
            guard.active_model_id.clone_from(&target.model_id);
            guard.loaded_lru.push_back(LoadedResidentEntry {
                model_id: target.model_id.clone(),
                backend: newly_loaded,
                leases: slot_leases,
            });
            drop(guard);
        }
        Ok(leased_backend)
    }
}

impl InferenceBackend for MultiModelSwitcherBackend {
    fn model_name(&self) -> &str {
        &self.primary_model_id
    }

    fn hosted_model_entries(&self) -> Vec<HostedModelSummary> {
        self.registry
            .iter()
            .map(|entry| HostedModelSummary {
                id: entry.model_id.clone(),
                capabilities: Some(entry.capabilities.clone()),
            })
            .collect()
    }

    fn resolve_backend_for_request(
        &self,
        requested_model: Option<&str>,
    ) -> Result<Option<Arc<dyn InferenceBackend>>, ApiError> {
        self.resolve_or_switch_model(requested_model).map(Some)
    }

    fn multimodal_config_tokens(
        &self,
    ) -> Option<crate::api::multimodal_plan::MultimodalConfigTokens> {
        self.current_active_leased()
            .and_then(|b| b.multimodal_config_tokens())
    }

    fn chat_template_style(&self) -> Result<ChatTemplateStyle, ChatTemplateStyleError> {
        match self.current_active_leased() {
            Some(b) => b.chat_template_style(),
            None => self.primary_template_style.clone(),
        }
    }

    fn model_descriptor(&self) -> ModelDescriptor {
        self.current_active_leased()
            .map_or_else(|| self.primary_descriptor.clone(), |b| b.model_descriptor())
    }

    fn tokenizer(&self) -> Option<Arc<dyn flm_tokenizer::Tokenizer>> {
        self.current_active_leased().and_then(|b| b.tokenizer())
    }

    fn encode(&self, prompt: &str, add_special: bool) -> Result<Vec<u32>, String> {
        let active = self
            .current_active_leased()
            .ok_or_else(|| "No active model loaded in MultiModelSwitcherBackend".to_owned())?;
        active.encode(prompt, add_special)
    }

    fn encode_with_options(
        &self,
        prompt: &str,
        options: flm_tokenizer::EncodeOptions,
    ) -> Result<Vec<u32>, String> {
        let active = self
            .current_active_leased()
            .ok_or_else(|| "No active model loaded in MultiModelSwitcherBackend".to_owned())?;
        active.encode_with_options(prompt, options)
    }

    fn decode(&self, tokens: &[u32]) -> Result<String, String> {
        let active = self
            .current_active_leased()
            .ok_or_else(|| "No active model loaded in MultiModelSwitcherBackend".to_owned())?;
        active.decode(tokens)
    }

    fn default_gen_config(&self) -> GenerationConfig {
        self.current_active_leased()
            .map_or_else(GenerationConfig::default, |b| b.default_gen_config())
    }

    fn generate_stream(
        &self,
        prompt: &str,
        config: Option<&GenerationConfig>,
        max_tokens: Option<usize>,
        seed: Option<u64>,
        greedy: bool,
        callback: &mut dyn FnMut(&str, u32) -> Result<bool, String>,
    ) -> Result<String, String> {
        let active = self
            .current_active_leased()
            .ok_or_else(|| "No active model loaded in MultiModelSwitcherBackend".to_owned())?;
        active.generate_stream(prompt, config, max_tokens, seed, greedy, callback)
    }

    fn generate_stream_with_plan(
        &self,
        prompt: &str,
        opts: &StreamGenerationOptions<'_>,
        callback: &mut dyn FnMut(&str, u32) -> Result<bool, String>,
    ) -> Result<String, String> {
        let active = self
            .current_active_leased()
            .ok_or_else(|| "No active model loaded in MultiModelSwitcherBackend".to_owned())?;
        active.generate_stream_with_plan(prompt, opts, callback)
    }

    fn max_context_length(&self) -> Option<usize> {
        self.current_active_leased()
            .and_then(|b| b.max_context_length())
    }

    fn adapter_name(&self) -> String {
        self.current_active_leased()
            .map_or_else(|| "multi-model-switcher".to_owned(), |b| b.adapter_name())
    }
}
