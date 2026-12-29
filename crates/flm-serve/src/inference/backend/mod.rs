//! `RuntimeBackend` bridging `flm-serve` to `flm-runtime` scheduler (`FLM-SERVE-1`, `L76.F.6`).
//!
//! Wires `flm-runtime::Runtime`, `flm-runtime::LocalBackend`, `x-flm-session` pinning (`SessionId`),
//! `TenantScope` isolation (`TenantRegistry`), `RadixKvCache` prefix cache reuse across turns, and
//! `PrefillAdmissionQueue` gated prefill admission queues into `flm-serve`.

#![forbid(unsafe_code)]

use std::{
    collections::{BTreeMap, BTreeSet, HashMap},
    future::Future,
    pin::Pin,
    sync::{
        Arc, Mutex,
        atomic::{AtomicUsize, Ordering},
    },
    time::Duration,
};

use flm_common::GenerationConfig;
use flm_runtime::{
    GenerateRequest, LocalBackend, PrefillAdmissionQueue, PrefillAdmissionTracker, RadixKvCache,
    Runtime, RuntimeOptions, SessionId, TenantRegistry,
};
use tokio::sync::Notify;

use crate::{
    backend::InferenceBackend,
    error::ApiError,
    inference::lora_cache::{
        AdapterCacheKey, ScopedCachedCount, ScopedSessionState, SessionHistoryEntry,
        current_effective_adapter_digest, resolve_effective_adapter_identity,
    },
    names,
};

/// Default adapter identifier reported by [`RuntimeBackend`].
pub const RUNTIME_BACKEND_ADAPTER_NAME: &str = "flm-runtime-scheduler";

/// Default model name used when constructing [`RuntimeBackend`] directly from [`Runtime`].
pub const DEFAULT_RUNTIME_MODEL_NAME: &str = "flm-runtime-model";

/// Default tenant label when no API key or `x-flm-tenant` header is present.
pub const DEFAULT_PUBLIC_TENANT_LABEL: &str = "public";

/// Default synthetic channel capacity for [`PrefillAdmissionQueue`] items.
pub(crate) const ADMISSION_QUEUE_EVENT_CAPACITY: usize = 8;

/// Priority header value for `RunPriority::Interactive`.
pub const PRIORITY_HEADER_INTERACTIVE: &str = "interactive";
/// Priority header value for `RunPriority::Background` (standard/default).
pub const PRIORITY_HEADER_STANDARD: &str = "standard";
/// Priority header value for `RunPriority::Background`.
pub const PRIORITY_HEADER_BACKGROUND: &str = "background";
/// Priority header value for `RunPriority::Bulk`.
pub const PRIORITY_HEADER_BULK: &str = "bulk";

/// Bridge implementation of [`InferenceBackend`] backed by [`flm_runtime::Runtime`].
///
/// Integrates [`flm_runtime::QuantumPolicy`], [`flm_runtime::BatchCoalescingWindow`],
/// [`flm_runtime::prefix_cache::RollingPrefixRing`], [`RadixKvCache`], [`TenantRegistry`],
/// and [`PrefillAdmissionQueue`] (`FLM-SERVE-1`, `L76.F.6`, `L139.B.2`, `L140.C.4`, `L168.A.7`).
#[derive(Debug)]
pub struct RuntimeBackend {
    pub(crate) model_name: String,
    pub(crate) runtime: Option<Arc<Runtime>>,
    pub(crate) local_backend: Option<Arc<LocalBackend>>,
    pub(crate) tokenizer_override: Option<Arc<dyn flm_tokenizer::Tokenizer>>,
    pub(crate) options: RuntimeOptions,
    pub(crate) quantum_policy: flm_runtime::QuantumPolicy,
    pub(crate) coalescing_window: flm_runtime::BatchCoalescingWindow,
    pub(crate) chat_template_style_override: Option<crate::inference::template::ChatTemplateStyle>,
    pub(crate) model_descriptor_override: Option<crate::inference::descriptor::ModelDescriptor>,
    pub(crate) multimodal_config_tokens:
        Option<crate::api::multimodal_plan::MultimodalConfigTokens>,
    pub(crate) platform_override: Option<crate::api::tool_dto::Platform>,
    pub(crate) execution_path_override: Option<&'static str>,
    pub(crate) prefix_ring_dir: Option<std::path::PathBuf>,
    pub(crate) session_turn_chunks: Arc<Mutex<BTreeMap<String, usize>>>,
    pub(crate) session_rolling_checkpoints: Arc<Mutex<BTreeMap<String, std::path::PathBuf>>>,
    pub(crate) session_checkpoint_stats:
        Arc<Mutex<BTreeMap<String, crate::inference::lora_cache::RollingCheckpointWriteStats>>>,
    pub(crate) session_states: Arc<Mutex<BTreeMap<String, ScopedSessionState>>>,
    pub(crate) prefill_tracker: Arc<PrefillAdmissionTracker>,
    pub(crate) prefill_queue: Arc<Mutex<PrefillAdmissionQueue>>,
    pub(crate) active_admitted_sessions: Arc<Mutex<BTreeSet<String>>>,
    pub(crate) prefill_notify: Arc<Notify>,
    pub(crate) prefill_gate_delay: Mutex<Duration>,
    pub(crate) next_enqueue_seq: AtomicUsize,
    pub(crate) tenant_registry: Arc<TenantRegistry>,
    pub(crate) radix_caches: Arc<Mutex<HashMap<AdapterCacheKey, RadixKvCache>>>,
    pub(crate) session_histories: Arc<Mutex<HashMap<SessionId, SessionHistoryEntry>>>,
    pub(crate) last_cached_tokens_by_session: Arc<Mutex<BTreeMap<String, ScopedCachedCount>>>,
    pub(crate) last_anonymous_cached_tokens: AtomicUsize,
    pub(crate) last_anonymous_adapter_digest: Arc<Mutex<flm_runtime::AdapterSetDigest>>,
    pub(crate) last_prompt_plan: Arc<Mutex<Option<flm_tokenizer::PromptPlan>>>,
    pub(crate) last_request_tools:
        Arc<Mutex<Option<Arc<[flm_tokenizer::chat_template::ToolSpec]>>>>,
    pub(crate) force_sampler_chain: bool,
    pub(crate) last_sampling_params: Arc<Mutex<Option<flm_common::sampling::SamplingParams>>>,
    pub(crate) last_sample_outputs: Arc<Mutex<Vec<flm_common::sampling::SampleOutput>>>,
    pub(crate) chunk_caches:
        Arc<Mutex<HashMap<AdapterCacheKey, crate::inference::chunk_cache::ChunkCache>>>,
    pub(crate) chunk_cache_min_tokens: AtomicUsize,
    pub(crate) max_sessions_limit: AtomicUsize,
    pub(crate) session_idle_ttl_ms: std::sync::atomic::AtomicU64,
    pub(crate) session_last_touched: Arc<Mutex<HashMap<SessionId, std::time::Instant>>>,
    pub(crate) rolling_ckpt_reused_tokens: std::sync::atomic::AtomicU64,
    pub(crate) rolling_ckpt_prefilled_tokens: std::sync::atomic::AtomicU64,
}

impl RuntimeBackend {
    /// Construct a new [`RuntimeBackend`] backed by a live [`flm_runtime::Runtime`].
    #[must_use]
    pub fn new(runtime: Arc<Runtime>) -> Self {
        Self::new_with_model(runtime, DEFAULT_RUNTIME_MODEL_NAME)
    }

    /// Construct a new [`RuntimeBackend`] backed by a live [`flm_runtime::Runtime`] and explicit `model_name` (`L139.B.2`).
    #[must_use]
    pub fn new_with_model(runtime: Arc<Runtime>, model_name: impl Into<String>) -> Self {
        let options = runtime.options().clone();
        let quantum_policy = flm_runtime::QuantumPolicy::from_scheduling(options.scheduling);
        let coalescing_window = flm_runtime::BatchCoalescingWindow::default();
        let prefix_ring_dir = options.state_tiering.spill_dir.clone();
        let local = Arc::new(LocalBackend::new(Arc::clone(&runtime)));
        let slots = options.effective_prefill_slots();
        let tracker = Arc::new(PrefillAdmissionTracker::new(slots));
        let queue = Arc::new(Mutex::new(PrefillAdmissionQueue::new(
            slots,
            Arc::clone(&tracker),
        )));
        let initial_max_sessions = options.max_sessions;
        Self {
            model_name: model_name.into(),
            runtime: Some(runtime),
            local_backend: Some(local),
            tokenizer_override: None,
            options,
            quantum_policy,
            coalescing_window,
            chat_template_style_override: None,
            model_descriptor_override: None,
            multimodal_config_tokens: None,
            platform_override: None,
            execution_path_override: None,
            prefix_ring_dir,
            session_turn_chunks: Arc::new(Mutex::new(BTreeMap::new())),
            session_rolling_checkpoints: Arc::new(Mutex::new(BTreeMap::new())),
            session_checkpoint_stats: Arc::new(Mutex::new(BTreeMap::new())),
            session_states: Arc::new(Mutex::new(BTreeMap::new())),
            prefill_tracker: tracker,
            prefill_queue: queue,
            active_admitted_sessions: Arc::new(Mutex::new(BTreeSet::new())),
            prefill_notify: Arc::new(Notify::new()),
            prefill_gate_delay: Mutex::new(Duration::ZERO),
            next_enqueue_seq: AtomicUsize::new(1),
            tenant_registry: Arc::new(TenantRegistry::new()),
            radix_caches: Arc::new(Mutex::new(HashMap::new())),
            session_histories: Arc::new(Mutex::new(HashMap::new())),
            last_cached_tokens_by_session: Arc::new(Mutex::new(BTreeMap::new())),
            last_anonymous_cached_tokens: AtomicUsize::new(0),
            last_anonymous_adapter_digest: Arc::new(Mutex::new(
                flm_runtime::AdapterSetDigest::EMPTY,
            )),
            last_prompt_plan: Arc::new(Mutex::new(None)),
            last_request_tools: Arc::new(Mutex::new(None)),
            force_sampler_chain: false,
            last_sampling_params: Arc::new(Mutex::new(None)),
            last_sample_outputs: Arc::new(Mutex::new(Vec::new())),
            chunk_caches: Arc::new(Mutex::new(HashMap::new())),
            chunk_cache_min_tokens: AtomicUsize::new(crate::config::DEFAULT_CACHE_REUSE_MIN_TOKENS),
            max_sessions_limit: AtomicUsize::new(
                initial_max_sessions
                    .unwrap_or(crate::config::DEFAULT_MAX_SESSIONS)
                    .max(1),
            ),
            session_idle_ttl_ms: std::sync::atomic::AtomicU64::new(
                crate::config::DEFAULT_SESSION_IDLE_TTL_SECS.saturating_mul(1000),
            ),
            session_last_touched: Arc::new(Mutex::new(HashMap::new())),
            rolling_ckpt_reused_tokens: std::sync::atomic::AtomicU64::new(0),
            rolling_ckpt_prefilled_tokens: std::sync::atomic::AtomicU64::new(0),
        }
    }

    /// Construct a new [`RuntimeBackend`] from an [`Arc<LocalBackend>`].
    #[must_use]
    pub fn from_local_backend(local_backend: Arc<LocalBackend>) -> Self {
        let runtime = Arc::clone(local_backend.runtime());
        let mut backend = Self::new(runtime);
        backend.local_backend = Some(local_backend);
        backend
    }

    /// Construct a [`RuntimeBackend`] configured with [`RuntimeOptions`] (`max_active_prefill_slots`,
    /// `max_sessions`, `scheduling`, etc.).
    #[must_use]
    pub fn with_options(model_name: impl Into<String>, options: RuntimeOptions) -> Self {
        let resolved_model = model_name.into();
        let quantum_policy = flm_runtime::QuantumPolicy::from_scheduling(options.scheduling);
        let coalescing_window = flm_runtime::BatchCoalescingWindow::default();
        let prefix_ring_dir = options.state_tiering.spill_dir.clone();
        let slots = options.effective_prefill_slots();
        let tracker = Arc::new(PrefillAdmissionTracker::new(slots));
        let queue = Arc::new(Mutex::new(PrefillAdmissionQueue::new(
            slots,
            Arc::clone(&tracker),
        )));
        let initial_max_sessions = options.max_sessions;
        Self {
            model_name: resolved_model,
            runtime: None,
            local_backend: None,
            tokenizer_override: None,
            options,
            quantum_policy,
            coalescing_window,
            chat_template_style_override: None,
            model_descriptor_override: None,
            multimodal_config_tokens: None,
            platform_override: None,
            execution_path_override: None,
            prefix_ring_dir,
            session_turn_chunks: Arc::new(Mutex::new(BTreeMap::new())),
            session_rolling_checkpoints: Arc::new(Mutex::new(BTreeMap::new())),
            session_checkpoint_stats: Arc::new(Mutex::new(BTreeMap::new())),
            session_states: Arc::new(Mutex::new(BTreeMap::new())),
            prefill_tracker: tracker,
            prefill_queue: queue,
            active_admitted_sessions: Arc::new(Mutex::new(BTreeSet::new())),
            prefill_notify: Arc::new(Notify::new()),
            prefill_gate_delay: Mutex::new(Duration::ZERO),
            next_enqueue_seq: AtomicUsize::new(1),
            tenant_registry: Arc::new(TenantRegistry::new()),
            radix_caches: Arc::new(Mutex::new(HashMap::new())),
            session_histories: Arc::new(Mutex::new(HashMap::new())),
            last_cached_tokens_by_session: Arc::new(Mutex::new(BTreeMap::new())),
            last_anonymous_cached_tokens: AtomicUsize::new(0),
            last_anonymous_adapter_digest: Arc::new(Mutex::new(
                flm_runtime::AdapterSetDigest::EMPTY,
            )),
            last_prompt_plan: Arc::new(Mutex::new(None)),
            last_request_tools: Arc::new(Mutex::new(None)),
            force_sampler_chain: false,
            last_sampling_params: Arc::new(Mutex::new(None)),
            last_sample_outputs: Arc::new(Mutex::new(Vec::new())),
            chunk_caches: Arc::new(Mutex::new(HashMap::new())),
            chunk_cache_min_tokens: AtomicUsize::new(crate::config::DEFAULT_CACHE_REUSE_MIN_TOKENS),
            max_sessions_limit: AtomicUsize::new(
                initial_max_sessions
                    .unwrap_or(crate::config::DEFAULT_MAX_SESSIONS)
                    .max(1),
            ),
            session_idle_ttl_ms: std::sync::atomic::AtomicU64::new(
                crate::config::DEFAULT_SESSION_IDLE_TTL_SECS.saturating_mul(1000),
            ),
            session_last_touched: Arc::new(Mutex::new(HashMap::new())),
            rolling_ckpt_reused_tokens: std::sync::atomic::AtomicU64::new(0),
            rolling_ckpt_prefilled_tokens: std::sync::atomic::AtomicU64::new(0),
        }
    }

    /// Attach an explicit [`flm_tokenizer::Tokenizer`] to this [`RuntimeBackend`] (`L168.A.7`).
    #[must_use]
    pub fn with_tokenizer(mut self, tokenizer: Arc<dyn flm_tokenizer::Tokenizer>) -> Self {
        self.tokenizer_override = Some(tokenizer);
        self
    }

    /// Return the active chunk-level cache reuse threshold in tokens (`0` disables) (`L145.A.1`).
    #[must_use]
    pub fn cache_reuse_min_tokens(&self) -> usize {
        self.chunk_cache_min_tokens.load(Ordering::Acquire)
    }

    /// Configure the chunk-level cache reuse threshold in tokens (`0` disables) (`L145.A.1`).
    #[must_use]
    pub fn with_cache_reuse_min_tokens(self, min_tokens: usize) -> Self {
        InferenceBackend::set_cache_reuse_min_tokens(&self, min_tokens);
        self
    }

    /// Override the model name advertised by this [`RuntimeBackend`] (`L139.B.2`).
    #[must_use]
    pub fn with_model_name(mut self, model_name: impl Into<String>) -> Self {
        self.model_name = model_name.into();
        self
    }

    /// Attach a pre-validated [`crate::inference::template::ChatTemplateStyle`] resolved at startup (`L139.B.2`).
    #[must_use]
    pub const fn with_chat_template_style(
        mut self,
        style: crate::inference::template::ChatTemplateStyle,
    ) -> Self {
        self.chat_template_style_override = Some(style);
        self
    }

    /// Attach a pre-computed [`crate::inference::descriptor::ModelDescriptor`] resolved at startup (`L139.B.2`).
    #[must_use]
    pub fn with_model_descriptor(
        mut self,
        descriptor: crate::inference::descriptor::ModelDescriptor,
    ) -> Self {
        self.model_descriptor_override = Some(descriptor);
        self
    }

    /// Load model-specific multimodal boundary/placeholder token IDs from `<model_dir>/config.json` (`L208.B`).
    #[must_use]
    pub fn with_model_dir(mut self, model_dir: &std::path::Path) -> Self {
        self.multimodal_config_tokens =
            crate::api::multimodal_plan::MultimodalConfigTokens::from_model_dir(model_dir);
        self
    }

    /// Attach explicit [`crate::api::multimodal_plan::MultimodalConfigTokens`] directly (`L208.B`).
    #[must_use]
    pub fn with_multimodal_config_tokens(
        mut self,
        tokens: crate::api::multimodal_plan::MultimodalConfigTokens,
    ) -> Self {
        self.multimodal_config_tokens = Some(tokens);
        self
    }

    /// Override the reported compute [`crate::api::tool_dto::Platform`] and execution path string (`L139.B.2`).
    #[must_use]
    pub const fn with_platform_and_execution_path(
        mut self,
        platform: crate::api::tool_dto::Platform,
        execution_path: &'static str,
    ) -> Self {
        self.platform_override = Some(platform);
        self.execution_path_override = Some(execution_path);
        self
    }

    /// Configure the directory where per-session [`flm_runtime::prefix_cache::RollingPrefixRing`]
    /// `.flmprefix.slot{0,1}` checkpoints are written (`L139.B.2`).
    #[must_use]
    pub fn with_prefix_ring_dir(mut self, dir: impl Into<std::path::PathBuf>) -> Self {
        self.prefix_ring_dir = Some(dir.into());
        self
    }

    pub(crate) fn vocab_bound(&self) -> usize {
        match self.runtime {
            Some(ref rt) => rt.engine().model.config.vocab_size.max(64),
            None => self
                .tokenizer_override
                .as_ref()
                .map_or(64, |tok| tok.vocab_size().max(64)),
        }
    }

    pub(crate) fn has_real_tokenizer(&self) -> bool {
        if self.tokenizer_override.is_some() {
            return true;
        }
        let Some(ref rt) = self.runtime else {
            return false;
        };
        let engine = rt.engine();
        match engine.tokenizer.encode("A", false) {
            Ok(tokens) => match tokens.first() {
                Some(&tok) => {
                    tok != 0
                        && usize::try_from(tok).is_ok_and(|u| u < engine.model.config.vocab_size)
                }
                None => false,
            },
            Err(err) => {
                tracing::debug!(error = %err, "Tokenizer probe failed in RuntimeBackend::has_real_tokenizer");
                false
            }
        }
    }
    fn execute_runtime_generation_with_scoped_tools(
        &self,
        prompt: &str,
        opts: &crate::backend::StreamGenerationOptions<'_>,
        scoped_tools: Arc<[flm_agent::ToolSpec]>,
        callback: &mut dyn FnMut(&str, u32) -> Result<bool, String>,
    ) -> Result<String, String> {
        use crate::inference::runtime_generation::f64_to_f32_lossy;

        let prompt_plan = Some(opts.prompt_plan);
        let config = opts.config;
        let (max_tokens, seed, greedy) = (opts.max_tokens, opts.seed, opts.greedy);
        let session_id = opts.session_id;

        if let Some(active_params) = crate::inference::sampler_exec::active_sampling_params() {
            self.record_sampling_params(&active_params);
            if self.force_sampler_chain
                || crate::inference::sampler_exec::requires_direct_sampler_chain(&active_params)
            {
                return self.execute_sampled_completion_for_session(
                    prompt,
                    prompt_plan,
                    session_id,
                    max_tokens,
                    &active_params,
                    callback,
                );
            }
        } else if self.force_sampler_chain {
            let fallback_cfg = config.cloned().unwrap_or_else(|| self.default_gen_config());
            let fallback_params = flm_common::sampling::SamplingOptions::from_generation_config(
                &fallback_cfg,
                seed,
                greedy,
            )
            .to_sampling_params();
            return self.execute_sampled_completion_for_session(
                prompt,
                prompt_plan,
                session_id,
                max_tokens,
                &fallback_params,
                callback,
            );
        }

        let Some(ref rt) = self.runtime else {
            return Err("RuntimeBackend::generate_stream requires an attached Runtime".to_owned());
        };
        if let Some(ctx) = crate::inference::sampler_exec::active_lora_context()
            && !Arc::ptr_eq(&ctx.manager, rt.lora_manager())
        {
            let fallback_cfg = config.cloned().unwrap_or_else(|| self.default_gen_config());
            let fallback_params = crate::inference::sampler_exec::active_sampling_params()
                .unwrap_or_else(|| {
                    flm_common::sampling::SamplingOptions::from_generation_config(
                        &fallback_cfg,
                        seed,
                        greedy,
                    )
                    .to_sampling_params()
                });
            return self.execute_sampled_completion_for_session(
                prompt,
                prompt_plan,
                session_id,
                max_tokens,
                &fallback_params,
                callback,
            );
        }

        let real_tok = self.has_real_tokenizer();
        let engine = rt.engine();
        let gen_cfg = config
            .cloned()
            .unwrap_or_else(|| engine.default_gen_config.clone());
        let temperature = f64_to_f32_lossy(gen_cfg.temperature, 0.7_f32);
        let top_p = Some(f64_to_f32_lossy(gen_cfg.top_p, 0.9_f32));
        let repetition_penalty = gen_cfg
            .repetition_penalty
            .map(|r| f64_to_f32_lossy(r, 1.0_f32));
        let plan_tokens = prompt_plan
            .map(flm_tokenizer::PromptPlan::flatten_tokens)
            .filter(|t| !t.is_empty());
        let resolved_tokens = match plan_tokens {
            Some(tokens) => tokens,
            None => self.encode(prompt, true)?,
        };
        let active_adapter =
            resolve_effective_adapter_identity(Some(rt.as_ref()), Some(&resolved_tokens))?;
        let config_fp = flm_runtime::ConfigFingerprint::from_config_with_adapter(
            &engine.model.config,
            active_adapter,
            None,
            engine.model.config.max_position_embeddings,
        );
        let request_lora =
            crate::inference::sampler_exec::active_lora_context().and_then(|ctx| ctx.request_lora);
        let effective_max_tokens = if real_tok {
            max_tokens
        } else {
            Some(max_tokens.map_or(2, |m| m.min(4)))
        };
        let active_tenant = crate::inference::sampler_exec::active_tenant_scope();
        let scope =
            match session_id.and_then(|sid| self.tenant_scope_for_session(&SessionId::new(sid))) {
                Some(sc) => sc.prefix_scope().clone(),
                None => flm_runtime::PrincipalScope::from_api_key(active_tenant.as_deref()),
            };
        let style = match self.chat_template_style() {
            Ok(s) => Some(s),
            Err(err) => {
                tracing::debug!(error = %err, "chat_template_style unavailable while assembling scoped-tools stop_tokens");
                None
            }
        };
        let stop_tokens = crate::inference::template::resolve_runtime_stop_tokens(
            engine.tokenizer.as_ref(),
            style,
            &[],
        );
        drop(engine);

        let req = GenerateRequest {
            prompt: Some(prompt.to_owned()),
            prompt_tokens: Some(resolved_tokens),
            config_fingerprint: Some(config_fp),
            scoped_tools: Some(scoped_tools),
            lora_adapters: request_lora,
            temperature,
            top_p,
            top_k: Some(gen_cfg.top_k),
            repetition_penalty,
            max_tokens: effective_max_tokens,
            seed,
            greedy,
            session_id: session_id.map(SessionId::new),
            scope,
            stop_tokens,
            ..GenerateRequest::default()
        };
        let active_digest = active_adapter.digest();
        let prior_cached = self.last_cached_prefix_tokens_for_digest(session_id, active_digest);
        if session_id.is_some() && prior_cached.is_none() {
            tracing::debug!(
                ?session_id,
                "no prior cached prefix tokens recorded for session and adapter digest"
            );
        }
        let mut handle = rt.submit(req).map_err(|err| err.to_string())?;
        self.drain_runtime_handle_events(
            &mut handle,
            session_id,
            active_digest,
            prior_cached,
            callback,
        )
    }
}

impl InferenceBackend for RuntimeBackend {
    fn model_name(&self) -> &str {
        &self.model_name
    }

    fn max_context_length(&self) -> Option<usize> {
        self.runtime
            .as_ref()
            .map(|rt| rt.engine().model.config.max_position_embeddings)
    }

    /// Derived from the startup override or the [`flm_common::ArchId`] of the model the attached
    /// runtime actually loaded; a bridge without a runtime has no model and therefore no template style.
    fn chat_template_style(
        &self,
    ) -> Result<
        crate::inference::template::ChatTemplateStyle,
        crate::inference::template::ChatTemplateStyleError,
    > {
        if let Some(style) = self.chat_template_style_override {
            return Ok(style);
        }
        self.runtime
            .as_ref()
            .and_then(|rt| {
                crate::inference::template::classify_model_type(
                    rt.engine().model.spec().arch.as_str(),
                )
            })
            .or_else(|| crate::inference::template::classify_model_type(&self.model_name))
            .ok_or_else(
                || crate::inference::template::ChatTemplateStyleError::Undeclared {
                    model: self.model_name.clone(),
                },
            )
    }

    /// Returns the startup [`crate::inference::descriptor::ModelDescriptor`] if attached, or a
    /// descriptor populated with the loaded architecture family.
    fn model_descriptor(&self) -> crate::inference::descriptor::ModelDescriptor {
        if let Some(ref desc) = self.model_descriptor_override {
            return desc.clone();
        }
        let mut descriptor = crate::inference::descriptor::ModelDescriptor::unknown();
        descriptor.family = self
            .runtime
            .as_ref()
            .map(|rt| rt.engine().model.spec().arch.as_str().to_owned());
        descriptor
    }

    fn multimodal_config_tokens(
        &self,
    ) -> Option<crate::api::multimodal_plan::MultimodalConfigTokens> {
        self.multimodal_config_tokens.clone()
    }

    fn tokenizer(&self) -> Option<Arc<dyn flm_tokenizer::Tokenizer>> {
        if let Some(ref tok) = self.tokenizer_override {
            return Some(Arc::clone(tok));
        }
        self.runtime
            .as_ref()
            .map(|rt| Arc::clone(&rt.engine().tokenizer))
    }

    fn encode(&self, prompt: &str, add_special: bool) -> Result<Vec<u32>, String> {
        if let Some(ref tok) = self.tokenizer_override {
            return tok.encode(prompt, add_special).map_err(|e| e.to_string());
        }
        let Some(ref rt) = self.runtime else {
            return Err(
                "RuntimeBackend::encode requires an attached Runtime or Tokenizer".to_owned(),
            );
        };
        rt.engine()
            .tokenizer
            .encode(prompt, add_special)
            .map_err(|e| e.to_string())
    }

    fn decode(&self, tokens: &[u32]) -> Result<String, String> {
        if let Some(ref tok) = self.tokenizer_override {
            return tok.decode(tokens, false).map_err(|e| e.to_string());
        }
        let Some(ref rt) = self.runtime else {
            return Err(
                "RuntimeBackend::decode requires an attached Runtime or Tokenizer".to_owned(),
            );
        };
        rt.engine()
            .tokenizer
            .decode(tokens, false)
            .map_err(|e| e.to_string())
    }

    fn default_gen_config(&self) -> GenerationConfig {
        self.runtime
            .as_ref()
            .map_or_else(GenerationConfig::default, |rt| {
                rt.engine().default_gen_config.clone()
            })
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
        self.execute_runtime_generation(
            prompt,
            None,
            config,
            (max_tokens, seed, greedy),
            None,
            callback,
        )
    }

    fn generate_stream_with_plan(
        &self,
        prompt: &str,
        opts: &crate::backend::StreamGenerationOptions<'_>,
        callback: &mut dyn FnMut(&str, u32) -> Result<bool, String>,
    ) -> Result<String, String> {
        {
            let mut guard = self.last_prompt_plan.lock().unwrap_or_else(|poisoned| {
                tracing::warn!(error = %poisoned, "last_prompt_plan mutex poisoned; recovering");
                poisoned.into_inner()
            });
            *guard = Some(opts.prompt_plan.clone());
        }
        let scoped_tok_tools: Arc<[flm_tokenizer::chat_template::ToolSpec]> =
            if opts.tools.is_empty() {
                Arc::from([])
            } else {
                Arc::from(opts.tools)
            };
        {
            let mut tools_guard = self.last_request_tools.lock().unwrap_or_else(|poisoned| {
                tracing::warn!(error = %poisoned, "last_request_tools mutex poisoned; recovering");
                poisoned.into_inner()
            });
            *tools_guard = (!opts.tools.is_empty()).then(|| Arc::clone(&scoped_tok_tools));
        }
        let scoped_agent_tools = (!opts.tools.is_empty()).then(|| {
            crate::inference::lora_cache::convert_serve_tools_to_scoped_arc(&scoped_tok_tools)
        });
        if let Some(ref rt) = self.runtime
            && opts.prompt_plan.has_media()
        {
            let media_supported = {
                let engine = rt.engine();
                crate::inference::sampler_exec::prompt_plan_media_supported_by_model(
                    &engine.model,
                    opts.prompt_plan,
                )
            };
            if media_supported {
                let sampling_params = crate::inference::sampler_exec::active_sampling_params()
                    .unwrap_or_else(|| {
                        let cfg = opts
                            .config
                            .cloned()
                            .unwrap_or_else(|| self.default_gen_config());
                        flm_common::sampling::SamplingOptions::from_generation_config(
                            &cfg,
                            opts.seed,
                            opts.greedy,
                        )
                        .to_sampling_params()
                    });
                return self.execute_sampled_completion_for_session(
                    prompt,
                    Some(opts.prompt_plan),
                    opts.session_id,
                    opts.max_tokens,
                    &sampling_params,
                    callback,
                );
            }
        }
        if let Some(scoped_tools) = scoped_agent_tools {
            self.execute_runtime_generation_with_scoped_tools(prompt, opts, scoped_tools, callback)
        } else {
            self.execute_runtime_generation(
                prompt,
                Some(opts.prompt_plan),
                opts.config,
                (opts.max_tokens, opts.seed, opts.greedy),
                opts.session_id,
                callback,
            )
        }
    }

    fn embed(&self, tokens: &[u32], dims: usize) -> Result<Vec<f32>, String> {
        let Some(ref rt) = self.runtime else {
            return Err(
                "RuntimeBackend::embed requires an attached Runtime with loaded model weights"
                    .to_owned(),
            );
        };
        crate::backend::embed_model_tokens(&rt.engine().model, tokens, dims)
    }

    fn adapter_name(&self) -> String {
        if let Some(ref rt) = self.runtime {
            return rt.engine().model.context.name().to_owned();
        }
        RUNTIME_BACKEND_ADAPTER_NAME.to_owned()
    }

    fn platform(&self) -> crate::api::tool_dto::Platform {
        if let Some(platform) = self.platform_override {
            return platform;
        }
        if let Some(ref rt) = self.runtime {
            let engine = rt.engine();
            if engine.force_cpu
                || engine
                    .model
                    .context
                    .name()
                    .to_ascii_lowercase()
                    .contains("cpu")
            {
                return crate::api::tool_dto::Platform::Cpu;
            }
            return crate::api::tool_dto::Platform::Vulkan;
        }
        crate::api::tool_dto::Platform::Cpu
    }

    fn execution_path(&self) -> &'static str {
        if let Some(path) = self.execution_path_override {
            return path;
        }
        if let Some(ref rt) = self.runtime {
            let engine = rt.engine();
            if engine.force_cpu
                || engine
                    .model
                    .context
                    .name()
                    .to_ascii_lowercase()
                    .contains("cpu")
            {
                return names::EXECUTION_PATH_CPU_REF;
            }
            return names::EXECUTION_PATH_VULKAN;
        }
        names::EXECUTION_PATH_CPU_REF
    }

    fn unified_memory(&self) -> bool {
        true
    }

    fn lora_manager(&self) -> Option<Arc<flm_runtime::lora::AdapterHotSwapManager>> {
        self.runtime
            .as_ref()
            .map(|rt| Arc::clone(rt.lora_manager()))
    }

    fn record_cached_prefix_tokens(&self, session_id: Option<&str>, count: usize) {
        let digest = current_effective_adapter_digest(self.runtime.as_deref())
            .unwrap_or(flm_runtime::AdapterSetDigest::EMPTY);
        self.record_cached_prefix_tokens_for_digest(session_id, digest, count);
    }

    fn last_cached_prefix_tokens(&self, session_id: Option<&str>) -> Option<usize> {
        let current_digest = current_effective_adapter_digest(self.runtime.as_deref())?;
        if let Some(sid) = session_id {
            let guard = self.last_cached_tokens_by_session.lock().unwrap_or_else(|poisoned| {
                tracing::warn!(error = %poisoned, "last_cached_tokens_by_session mutex poisoned; recovering");
                poisoned.into_inner()
            });
            return guard
                .get(sid)
                .and_then(|entry| entry.count_if_matching(current_digest));
        }
        let stored_anon = *self.last_anonymous_adapter_digest.lock().unwrap_or_else(|poisoned| {
            tracing::warn!(error = %poisoned, "last_anonymous_adapter_digest mutex poisoned; recovering");
            poisoned.into_inner()
        });
        if stored_anon != current_digest {
            return Some(0);
        }
        Some(self.last_anonymous_cached_tokens.load(Ordering::Relaxed))
    }

    fn prepare_session_turn(
        &self,
        session_id: Option<&str>,
        tenant_id: Option<&str>,
        prompt: &str,
    ) -> Result<Option<usize>, ApiError> {
        self.prepare_session_turn_impl(
            session_id,
            tenant_id,
            prompt,
            crate::backend::SessionTurnCheckpointPolicy::EagerRollingCheckpoint,
        )
    }

    fn prepare_session_turn_with_policy(
        &self,
        session_id: Option<&str>,
        tenant_id: Option<&str>,
        prompt: &str,
        checkpoint_policy: crate::backend::SessionTurnCheckpointPolicy,
    ) -> Result<Option<usize>, ApiError> {
        self.prepare_session_turn_impl(session_id, tenant_id, prompt, checkpoint_policy)
    }

    fn enter_prefill_slot<'a>(
        &'a self,
        session_id: Option<&'a str>,
        priority: Option<&'a str>,
    ) -> Pin<Box<dyn Future<Output = ()> + Send + 'a>> {
        self.enter_prefill_slot_impl(session_id, priority)
    }

    fn acquire_prefill_slot<'a>(
        &'a self,
        session_id: Option<&'a str>,
        priority: Option<&'a str>,
    ) -> Pin<Box<dyn Future<Output = crate::backend::PrefillTurnSlotPermit> + Send + 'a>> {
        self.acquire_prefill_slot_impl(session_id, priority)
    }

    fn queue_depth(&self) -> usize {
        let stats = self.prefill_tracker.snapshot();
        let rt_in_flight = self.runtime.as_ref().map_or(0, |rt| rt.in_flight_count());
        stats.queued_requests.saturating_add(rt_in_flight)
    }

    fn cache_reuse_min_tokens(&self) -> usize {
        self.chunk_cache_min_tokens.load(Ordering::Acquire)
    }

    fn set_cache_reuse_min_tokens(&self, min_tokens: usize) {
        self.chunk_cache_min_tokens
            .store(min_tokens, Ordering::Release);
        let mut guard = self.chunk_caches.lock().unwrap_or_else(|poisoned| {
            tracing::warn!(error = %poisoned, "chunk_caches mutex poisoned; recovering");
            poisoned.into_inner()
        });
        for cache in guard.values_mut() {
            cache.set_min_tokens(min_tokens);
        }
    }

    fn apply_serve_session_limits(&self, max_sessions: usize, session_idle_ttl: Duration) {
        const MAX_SESSION_IDLE_TTL_SECS: u64 = 86_400 * 365;
        self.max_sessions_limit
            .store(max_sessions.max(1), Ordering::Release);
        let ttl_ms = session_idle_ttl
            .as_secs()
            .min(MAX_SESSION_IDLE_TTL_SECS)
            .saturating_mul(1_000)
            .saturating_add(u64::from(session_idle_ttl.subsec_millis()));
        self.session_idle_ttl_ms.store(ttl_ms, Ordering::Release);
    }
}

#[cfg(test)]
mod tests {
    use flm_config::{DiscordChannelConfig, SlackChannelConfig};

    use super::*;
    use crate::channels::{
        ChannelAdapter, OutboundChannelCard,
        adapters::{DiscordGatewayAdapter, SlackSocketModeAdapter},
    };

    #[tokio::test]
    async fn test_l167_b2_embed_without_runtime_errors_and_slack_discord_send_card_wires_http() {
        let backend = RuntimeBackend::with_options("unmounted-test", RuntimeOptions::default());
        let emb_res = backend.embed(&[1, 2, 3], 16);
        assert!(
            emb_res.is_err(),
            "RuntimeBackend::embed without an attached Runtime must return Err instead of synthetic sine/cosine embeddings"
        );
        assert!(
            backend.encode("hello", false).is_err(),
            "RuntimeBackend::encode without an attached Runtime or Tokenizer must return Err"
        );
        assert!(
            backend.decode(&[1, 2]).is_err(),
            "RuntimeBackend::decode without an attached Runtime or Tokenizer must return Err"
        );
        match backend.generate_stream("hello", None, None, None, false, &mut |_, _| Ok(true)) {
            Ok(unexpected) => panic!(
                "RuntimeBackend::generate_stream without an attached Runtime must return Err, got {unexpected:?}"
            ),
            Err(err) => assert_ne!(err, ""),
        }
        match backend.execute_sampled_completion_with_logprobs(
            "hello",
            None,
            Some(4),
            &flm_common::sampling::SamplingParams::default(),
            &mut |_, _| Ok(true),
        ) {
            Ok(unexpected) => panic!(
                "RuntimeBackend::execute_sampled_completion_with_logprobs without an attached Runtime must return Err, got {unexpected:?}"
            ),
            Err(err) => assert_ne!(err, ""),
        }
        let unattached_emb_engine = crate::backend::EmbeddingEngine::unattached();
        match unattached_emb_engine.embed_batch(&["hello"], 16) {
            Ok(unexpected) => panic!(
                "EmbeddingEngine::embed_batch without an attached Runtime or Tokenizer must return Err, got {unexpected:?}"
            ),
            Err(err) => assert_ne!(err, ""),
        }

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind loopback");
        let addr = listener.local_addr().expect("local_addr");
        let server_task = tokio::spawn(async move {
            const TEST_HTTP_OK_RESPONSE: &[u8] = b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: 21\r\nConnection: close\r\n\r\n{\"ok\":true,\"ts\":\"1\"}";
            for _ in 0..2 {
                match listener.accept().await {
                    Ok((mut stream, _)) => {
                        if let Err(err) = crate::test_http::read_http_request_and_reply(
                            &mut stream,
                            TEST_HTTP_OK_RESPONSE,
                        )
                        .await
                        {
                            tracing::warn!(error = %err, "loopback HTTP reply failed in test");
                        }
                    }
                    Err(err) => {
                        tracing::warn!(error = %err, "loopback accept failed in test");
                    }
                }
            }
        });

        let slack = SlackSocketModeAdapter::from_config(SlackChannelConfig {
            enabled: true,
            bot_token_secret: "xoxb-test".to_owned(),
            app_token_secret: format!("http://{addr}/api/chat.postMessage"),
            allowed_sender_ids: vec!["U1".to_owned()],
            ..SlackChannelConfig::default()
        })
        .expect("slack adapter");
        let slack_card = OutboundChannelCard {
            chat_id: "C123".to_owned(),
            thread_id: None,
            text: "Slack test card".to_owned(),
            buttons: Vec::new(),
        };
        let slack_resp = slack
            .send_card(&slack_card)
            .await
            .expect("slack send_card over HTTP");
        assert_eq!(slack_resp.get("ts").and_then(|v| v.as_str()), Some("1"));

        let discord = DiscordGatewayAdapter::from_config(DiscordChannelConfig {
            enabled: true,
            bot_token_secret: "discord-bot-tok".to_owned(),
            application_id: Some(format!("http://{addr}/api/v10/channels/123/messages")),
            allowed_sender_ids: vec!["D1".to_owned()],
            ..DiscordChannelConfig::default()
        })
        .expect("discord adapter");
        let discord_card = OutboundChannelCard {
            chat_id: "123".to_owned(),
            thread_id: None,
            text: "Discord test card".to_owned(),
            buttons: Vec::new(),
        };
        let discord_resp = discord
            .send_card(&discord_card)
            .await
            .expect("discord send_card over HTTP");
        assert_eq!(discord_resp.get("ts").and_then(|v| v.as_str()), Some("1"));

        server_task.await.expect("server task");
    }
}
