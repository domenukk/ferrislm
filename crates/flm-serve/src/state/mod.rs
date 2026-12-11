//! Application server state shared across connection handlers.
//!
//! Enforces `docs/design/serve.md` §16.6: [`AppState`] encapsulates the active [`InferenceBackend`],
//! operational limits in [`ServeConfig`], and synchronization.

#![forbid(unsafe_code)]

#[cfg(not(target_arch = "wasm32"))]
mod direct_return;
mod metrics;

use std::sync::{
    Arc, Mutex,
    atomic::{AtomicBool, AtomicU64, Ordering},
};

pub use metrics::{LATENCY_HISTOGRAM_BUCKETS_SECS, LatencyHistogram, LatencyHistogramSnapshot};

use crate::{backend::InferenceBackend, config::ServeConfig, middleware::ratelimit::RateLimiter};

/// Global atomic counter for generating monotonically increasing request IDs.
pub static REQUEST_COUNTER: AtomicU64 = AtomicU64::new(1);

/// Default resident weight pool baseline in bytes when `ModelDescriptor::size_bytes` is unavailable.
pub const DEFAULT_RESIDENT_MODEL_POOL_BYTES: u64 = 64 * 1024 * 1024;

/// Active KV cache reservation unit in bytes per in-flight token when no runtime stats override it.
pub const KV_BYTES_PER_ACTIVE_TOKEN: u64 = 4096;

/// Active KV block reservation unit in bytes per active runtime session.
pub const KV_BYTES_PER_RUNTIME_SESSION: u64 = 65_536;

/// RAII guard reserving active in-flight KV cache bytes for an ephemeral request (`L174.D.1`).
#[derive(Debug)]
pub struct ActiveKvReservationGuard {
    state: Arc<AppState>,
    reserved_bytes: u64,
}

impl ActiveKvReservationGuard {
    /// Reserve additional active KV cache bytes for newly decoded tokens.
    pub fn add_tokens(&mut self, token_count: usize) {
        let extra = match u64::try_from(token_count) {
            Ok(count) => count.saturating_mul(KV_BYTES_PER_ACTIVE_TOKEN),
            Err(_overflow) => 0,
        };
        if extra > 0 {
            self.state
                .active_kv_used_bytes
                .fetch_add(extra, Ordering::AcqRel);
            self.reserved_bytes = self.reserved_bytes.saturating_add(extra);
        }
    }

    /// Return the total KV bytes currently held by this reservation guard.
    #[must_use]
    pub const fn reserved_bytes(&self) -> u64 {
        self.reserved_bytes
    }
}

impl Drop for ActiveKvReservationGuard {
    fn drop(&mut self) {
        let to_release = self.reserved_bytes;
        if to_release > 0
            && let Err(err) = self.state.active_kv_used_bytes.try_update(
                Ordering::AcqRel,
                Ordering::Acquire,
                |cur| Some(cur.saturating_sub(to_release)),
            )
        {
            tracing::warn!("Failed to release active KV reservation bytes ({to_release}): {err}");
        }
    }
}

/// RAII guard managing active request lifecycle and triggering cancellation on drop.
#[derive(Debug)]
pub struct RequestGuard {
    state: Arc<AppState>,
    cancel_token: Arc<AtomicBool>,
}

impl RequestGuard {
    /// Create a new request guard, incrementing active requests.
    #[must_use]
    pub fn new(state: Arc<AppState>, cancel_token: Arc<AtomicBool>) -> Self {
        state.track_request_start();
        Self {
            state,
            cancel_token,
        }
    }

    /// Access the shared atomic cancellation token.
    #[must_use]
    pub const fn cancel_token(&self) -> &Arc<AtomicBool> {
        &self.cancel_token
    }
}

impl Drop for RequestGuard {
    fn drop(&mut self) {
        self.cancel_token.store(true, Ordering::Release);
        self.state.track_request_end();
    }
}

static NEXT_APP_STATE_ID: AtomicU64 = AtomicU64::new(1);

/// Shared application state managed by the server runtime.
#[derive(Debug)]
pub struct AppState {
    /// Monotonic process-unique state identifier preventing ABA pointer reuse (`BUG-04`).
    state_id: u64,
    /// Active inference backend serving requests.
    pub backend: Arc<dyn InferenceBackend>,
    /// Resolved server configuration and policy limits.
    pub config: ServeConfig,
    /// Mutex serializing model execution runs across threads.
    pub inference_lock: Arc<Mutex<()>>,
    /// Optional in-memory token-bucket rate limiter.
    pub rate_limiter: Option<RateLimiter>,
    /// Per-token quota, RPM/TPM, and token budget tracker.
    pub quota_tracker: crate::quota::TokenQuotaTracker,
    /// Flag indicating whether the server has received a shutdown signal.
    pub shutdown: Arc<AtomicBool>,
    /// Number of active requests currently being processed.
    pub active_requests: AtomicU64,
    /// Number of requests currently deferred waiting for a decode slot (`L145.B.1`).
    pub deferred_requests: AtomicU64,
    /// Total number of requests processed.
    pub total_requests: AtomicU64,
    /// Total number of prompt tokens processed.
    pub total_prompt_tokens: AtomicU64,
    /// Cumulative nanoseconds spent in prompt evaluation (`L145.B.1`).
    pub total_prompt_nanos: AtomicU64,
    /// Total number of completion tokens generated.
    pub total_completion_tokens: AtomicU64,
    /// Cumulative nanoseconds spent in token generation / decode (`L145.B.1`).
    pub total_decode_nanos: AtomicU64,
    /// Total number of decode forward-pass invocations (`L145.B.1`).
    pub total_decode_calls: AtomicU64,
    /// Cumulative sum of active sessions across decode calls (`L145.B.1`).
    pub total_busy_sessions_decode_sum: AtomicU64,
    /// High-water mark of total context tokens processed in a single request (`L145.B.1`).
    pub max_tokens_observed: AtomicU64,
    /// Total number of prompt tokens reused via prefix caching.
    pub total_prefix_reused_tokens: AtomicU64,
    /// Total number of prefix cache lookup hits.
    pub prefix_cache_hits: AtomicU64,
    /// Total number of prefix cache lookup misses.
    pub prefix_cache_misses: AtomicU64,
    /// Speculative draft tokens proposed per [`crate::names::DrafterKind`] (`L145.B.1`).
    pub spec_draft_tokens: [AtomicU64; 3],
    /// Speculative draft tokens accepted per [`crate::names::DrafterKind`] (`L145.B.1`).
    pub spec_accepted_tokens: [AtomicU64; 3],
    /// Total number of speculative drafting rounds executed (`L145.B.1`).
    pub spec_drafts_total: AtomicU64,
    /// Speculative draft tokens accepted per draft position (`pos="0..3"`, `L145.B.1`).
    pub spec_accepted_per_pos: [AtomicU64; 4],
    /// Time-to-first-token latency histogram in seconds (`L145.B.1`).
    pub ttft_histogram: LatencyHistogram,
    /// Inter-token decode latency histogram in seconds (`L145.B.1`).
    pub itl_histogram: LatencyHistogram,
    /// Admission queue wait duration histogram in seconds (`L145.B.1`).
    pub queue_wait_histogram: LatencyHistogram,
    /// Latest measured tokens-per-second encoded as IEEE-754 f64 bits.
    pub last_tokens_per_second_bits: AtomicU64,
    /// Latest measured time-to-first-token (ms) encoded as IEEE-754 f64 bits.
    pub last_ttft_ms_bits: AtomicU64,
    /// Latest measured inter-token latency (ms) encoded as IEEE-754 f64 bits.
    pub last_inter_token_latency_ms_bits: AtomicU64,
    /// Current resident model weight pool footprint in bytes.
    pub memory_pool_used_bytes: AtomicU64,
    /// Active in-flight KV cache bytes reserved by currently executing requests (`L174.D.1`).
    pub active_kv_used_bytes: AtomicU64,
    /// One-way binary ring forward frames pushed immediately to the next worker without blocking.
    pub one_way_forward_frames: AtomicU64,
    /// Chained binary ring result frames relayed backwards toward `Phone 0`.
    pub reverse_relay_frames: AtomicU64,
    /// Tail binary ring result frames delivered directly from this worker to `Phone 0`.
    pub direct_tail_deliveries: AtomicU64,
    /// Pre-parsed authentication key ring cached at state construction.
    cached_key_ring: Result<crate::auth_keys::ApiKeyRing, crate::error::ConfigError>,
    /// Persisted trajectory/session store backing the `/v1/flm/conversations` and
    /// `/v1/flm/session` routes.
    pub trajectory_store: TrajectoryStoreAttachment,
    /// `LoRA` adapter hot-swap manager (`L76.C.3`).
    #[cfg(not(target_arch = "wasm32"))]
    pub lora_manager: Arc<flm_runtime::lora::AdapterHotSwapManager>,
    /// Flight recorder capturing high-frequency runtime events (`L76.C.3`).
    #[cfg(not(target_arch = "wasm32"))]
    pub flight_recorder: Arc<flm_runtime::telemetry::FlightRecorder>,
    /// Optional attached execution runtime (`L76.C.3`).
    #[cfg(not(target_arch = "wasm32"))]
    pub runtime: Option<Arc<flm_runtime::Runtime>>,
    /// Concrete [`crate::inference::RuntimeBackend`] handle when constructed via [`Self::from_runtime`].
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) runtime_backend: Option<Arc<crate::inference::RuntimeBackend>>,
    /// Per-instance router model residency and `/models/sse` lifecycle hub (`L174.D.1`).
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) router_lifecycle_hub:
        Arc<Mutex<crate::api::llamacpp::router_lifecycle::StateRouterLifecycleHub>>,
    /// Cluster peer pool and prefix-affinity tracker (`L162.B.1`).
    #[cfg(not(target_arch = "wasm32"))]
    pub cluster_pool: Arc<crate::cluster_pool::ClusterPeerPool>,
    /// Capability-guarded direct-return registry served on `GET /v1/flm/layer-range/return`.
    #[cfg(not(target_arch = "wasm32"))]
    pub direct_return_registry: Arc<flm_runtime::ring_stream::DirectReturnRegistry>,
    /// Shutdown broadcast closing persistent ring `WebSockets` as soon as the router stops.
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) ring_ws_shutdown: tokio::sync::watch::Sender<bool>,
    /// Per-instance inbound [`crate::api::webhooks::WebhookHub`] (`B-08`).
    #[cfg(not(target_arch = "wasm32"))]
    pub webhook_hub: Arc<crate::api::webhooks::WebhookHub>,
    /// Optional explicit directory confining `LoRA` adapter files (`B-07`).
    pub(crate) lora_dir: Option<std::path::PathBuf>,
    /// Optional explicit models directory confining `LoRA` / model files (`B-07`).
    pub(crate) models_dir: Option<std::path::PathBuf>,
    /// Resolved `[placement]` policy for worker `GpuWake`, keep-alive, and P2P shard sharing.
    pub placement: flm_config::placement::PlacementConfig,
    /// Worker-side ring stage EMAs, keep-alive receipt, checkpoint, and `GpuWake` telemetry.
    #[cfg(not(target_arch = "wasm32"))]
    pub ring_telemetry: crate::api::layer_range::WorkerRingTelemetry,
    /// Optional mounted `LiquidAI/LFM3-Omni` audio codec decoder (`LiquidCodecDecoder`).
    pub liquid_codec_decoder: Option<Arc<flm_audio::LiquidCodecDecoder>>,
    /// Optional mounted `Qwen/Qwen3-TTS-12Hz` speech codec decoder (`Qwen3TtsCodecDecoder`).
    pub qwen3_tts_decoder: Option<Arc<flm_audio::Qwen3TtsCodecDecoder>>,
    /// Optional mounted `PocketTTS` speech synthesis model (`PocketTtsModel`).
    pub pocket_tts_model: Option<Arc<flm_audio::PocketTtsModel>>,
    /// Optional mounted image generation/editing backend (`MotFlowMatchingImageGenerator`, etc.).
    #[cfg(not(target_arch = "wasm32"))]
    pub image_generator: Option<Arc<dyn flm_model::vision::ImageGeneratorBackend>>,
    /// Optional mounted autoregressive discrete visual-token decoder (`VqImageTokenDecoder`).
    #[cfg(not(target_arch = "wasm32"))]
    pub vq_image_decoder: Option<Arc<flm_model::vision::VqImageTokenDecoder>>,
}

impl Drop for AppState {
    fn drop(&mut self) {
        #[cfg(not(target_arch = "wasm32"))]
        {
            crate::middleware::logging::remove_inference_request_logger_for_state_id(self.state_id);
            crate::api::flm::remove_recommendations_cache_for_state_id(self.state_id);
            crate::api::ollama::lifecycle::remove_ollama_lifecycle_for_state_id(self.state_id);
            crate::api::llamacpp::slots::remove_slot_persistence_for_state_id(self.state_id);
            crate::api::ide_context::remove_ide_hubs_for_state_id(self.state_id);
            crate::api::trajectory::remove_tenant_trajectory_state_for_state_id(self.state_id);
        }
    }
}

/// Whether a persisted [`flm_chat::ChatApp`] store is attached to this server instance.
#[derive(Debug, Clone, Default)]
pub enum TrajectoryStoreAttachment {
    /// Trajectory and session routes are served from this application store.
    Attached(Arc<flm_chat::ChatApp>),
    /// No store is attached; trajectory routes respond with a typed HTTP error.
    #[default]
    NotAttached,
}

impl AppState {
    /// Create a new [`AppState`] from an inference backend and configuration.
    #[must_use]
    pub fn new(backend: Arc<dyn InferenceBackend>, config: ServeConfig) -> Self {
        let rate_limiter = config.rate_limit_rpm.map(|rpm| {
            let default_burst = rpm.div_euclid(10).max(1);
            let burst = config.rate_limit_burst.unwrap_or(default_burst).max(1);
            RateLimiter::new(rpm, burst)
        });
        let cached_key_ring = config.key_ring();
        #[cfg(not(target_arch = "wasm32"))]
        let lora_manager = backend
            .lora_manager()
            .unwrap_or_else(|| Arc::new(flm_runtime::lora::AdapterHotSwapManager::new()));
        #[cfg(not(target_arch = "wasm32"))]
        let flight_recorder = Arc::new(flm_runtime::telemetry::FlightRecorder::default());
        #[cfg(not(target_arch = "wasm32"))]
        let cluster_pool = Arc::new(crate::cluster_pool::ClusterPeerPool::new(
            config.cluster_routing_mode,
            config.cluster_peers.clone(),
        ));
        let resident_weight_bytes = backend
            .model_descriptor()
            .size_bytes
            .unwrap_or(DEFAULT_RESIDENT_MODEL_POOL_BYTES);
        #[cfg(not(target_arch = "wasm32"))]
        let router_lifecycle_hub = Arc::new(Mutex::new(
            crate::api::llamacpp::router_lifecycle::StateRouterLifecycleHub::default(),
        ));
        if config.cache_reuse_min_tokens > 0 {
            backend.set_cache_reuse_min_tokens(config.cache_reuse_min_tokens);
        }
        backend.apply_serve_session_limits(config.max_sessions, config.session_idle_ttl);
        let state_id = NEXT_APP_STATE_ID.fetch_add(1, Ordering::Relaxed);
        #[cfg(not(target_arch = "wasm32"))]
        if let Some(ref log_path) = config.inference_requests_log_path {
            crate::middleware::logging::set_inference_requests_log_path_for_state_id(
                state_id,
                Some(log_path.clone()),
            );
        }

        #[cfg(not(target_arch = "wasm32"))]
        if config.placement.wire_keepalive_ms.is_some() {
            flm_runtime::ring_stream::global_binary_ring_pool()
                .set_keepalive_ms(config.placement.effective_wire_keepalive_ms());
        }
        let models_dir = config.models_dir.clone();
        let placement = config.placement.clone();

        let state = Self {
            state_id,
            backend,
            config,
            inference_lock: Arc::new(Mutex::new(())),
            rate_limiter,
            quota_tracker: crate::quota::TokenQuotaTracker::new(),
            shutdown: Arc::new(AtomicBool::new(false)),
            active_requests: AtomicU64::new(0),
            deferred_requests: AtomicU64::new(0),
            total_requests: AtomicU64::new(0),
            total_prompt_tokens: AtomicU64::new(0),
            total_prompt_nanos: AtomicU64::new(0),
            total_completion_tokens: AtomicU64::new(0),
            total_decode_nanos: AtomicU64::new(0),
            total_decode_calls: AtomicU64::new(0),
            total_busy_sessions_decode_sum: AtomicU64::new(0),
            max_tokens_observed: AtomicU64::new(0),
            total_prefix_reused_tokens: AtomicU64::new(0),
            prefix_cache_hits: AtomicU64::new(0),
            prefix_cache_misses: AtomicU64::new(0),
            spec_draft_tokens: std::array::from_fn(|_idx| AtomicU64::new(0)),
            spec_accepted_tokens: std::array::from_fn(|_idx| AtomicU64::new(0)),
            spec_drafts_total: AtomicU64::new(0),
            spec_accepted_per_pos: std::array::from_fn(|_idx| AtomicU64::new(0)),
            ttft_histogram: LatencyHistogram::default(),
            itl_histogram: LatencyHistogram::default(),
            queue_wait_histogram: LatencyHistogram::default(),
            last_tokens_per_second_bits: AtomicU64::new(0.0_f64.to_bits()),
            last_ttft_ms_bits: AtomicU64::new(0.0_f64.to_bits()),
            last_inter_token_latency_ms_bits: AtomicU64::new(0.0_f64.to_bits()),
            memory_pool_used_bytes: AtomicU64::new(resident_weight_bytes),
            active_kv_used_bytes: AtomicU64::new(0),
            one_way_forward_frames: AtomicU64::new(0),
            reverse_relay_frames: AtomicU64::new(0),
            direct_tail_deliveries: AtomicU64::new(0),
            cached_key_ring,
            trajectory_store: TrajectoryStoreAttachment::NotAttached,
            #[cfg(not(target_arch = "wasm32"))]
            lora_manager,
            #[cfg(not(target_arch = "wasm32"))]
            flight_recorder,
            #[cfg(not(target_arch = "wasm32"))]
            runtime: None,
            #[cfg(not(target_arch = "wasm32"))]
            runtime_backend: None,
            #[cfg(not(target_arch = "wasm32"))]
            router_lifecycle_hub,
            #[cfg(not(target_arch = "wasm32"))]
            cluster_pool,
            #[cfg(not(target_arch = "wasm32"))]
            direct_return_registry: Arc::new(
                flm_runtime::ring_stream::DirectReturnRegistry::default(),
            ),
            #[cfg(not(target_arch = "wasm32"))]
            ring_ws_shutdown: tokio::sync::watch::channel(false).0,
            #[cfg(not(target_arch = "wasm32"))]
            webhook_hub: Arc::new(crate::api::webhooks::WebhookHub::new()),
            lora_dir: None,
            models_dir,
            placement,
            #[cfg(not(target_arch = "wasm32"))]
            ring_telemetry: crate::api::layer_range::WorkerRingTelemetry::new(),
            liquid_codec_decoder: None,
            qwen3_tts_decoder: None,
            pocket_tts_model: None,
            #[cfg(not(target_arch = "wasm32"))]
            image_generator: None,
            #[cfg(not(target_arch = "wasm32"))]
            vq_image_decoder: None,
        };
        #[cfg(not(target_arch = "wasm32"))]
        state.attach_backend_direct_return();
        state
    }

    /// Confine `POST /v1/lora/load` adapter artifacts inside `lora_dir` (`B-07`).
    #[must_use]
    pub fn with_lora_dir(mut self, lora_dir: impl Into<std::path::PathBuf>) -> Self {
        self.lora_dir = Some(lora_dir.into());
        self
    }

    /// Confine model and `LoRA` adapter artifacts inside `models_dir` (`B-07`).
    #[must_use]
    pub fn with_models_dir(mut self, models_dir: impl Into<std::path::PathBuf>) -> Self {
        self.models_dir = Some(models_dir.into());
        self
    }

    /// Attach a resolved [`flm_config::placement::PlacementConfig`] (`gpu_prewake`, `p2p_shard_sharing`).
    #[must_use]
    pub fn with_placement_config(
        mut self,
        placement: flm_config::placement::PlacementConfig,
    ) -> Self {
        self.placement = placement;
        #[cfg(not(target_arch = "wasm32"))]
        self.attach_backend_direct_return();
        self
    }

    /// Attach a dedicated [`crate::api::webhooks::WebhookHub`] to this [`AppState`] (`B-08`).
    #[cfg(not(target_arch = "wasm32"))]
    #[must_use]
    pub fn with_webhook_hub(mut self, hub: Arc<crate::api::webhooks::WebhookHub>) -> Self {
        self.webhook_hub = hub;
        self
    }

    /// Return the monotonic process-unique identifier for this [`AppState`] instance (`BUG-04`).
    #[must_use]
    pub const fn state_id(&self) -> u64 {
        self.state_id
    }

    /// Acquire the synchronous model execution mutex, recovering and logging if poisoned (`BUG-04`).
    pub fn acquire_inference_lock(&self) -> std::sync::MutexGuard<'_, ()> {
        match self.inference_lock.lock() {
            Ok(guard) => guard,
            Err(poisoned) => {
                tracing::warn!(error = %poisoned, "AppState inference_lock mutex poisoned; recovering");
                poisoned.into_inner()
            }
        }
    }

    /// Authorize `requested_model` against the authenticated [`crate::auth_keys::NamedApiKey`]'s
    /// `allowed_models`, clamp `requested_max_tokens` to `max_tokens_per_request`, and reserve
    /// upfront token budget (`SEC-20`).
    ///
    /// # Errors
    /// Returns [`crate::error::ApiError`] (`403 Forbidden` or `429 Too Many Requests`) if model
    /// access or token budget is violated.
    pub fn authorize_and_reserve_model_quota(
        &self,
        auth_client: Option<&crate::auth_keys::AuthenticatedClient>,
        requested_model: Option<&str>,
        prompt_tokens: usize,
        requested_max_tokens: usize,
    ) -> Result<(usize, Option<crate::quota::TokenBudgetReservation>), crate::error::ApiError> {
        let mut max_tokens = requested_max_tokens.min(self.config.max_tokens_cap);
        let Some(client) = auth_client else {
            return Ok((max_tokens, None));
        };
        let Ok(ring) = self.key_ring() else {
            return Ok((max_tokens, None));
        };
        let Some(named_key) = ring.find_by_client(client) else {
            return Ok((max_tokens, None));
        };
        let model_to_check = requested_model
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| self.backend.model_name());
        if !named_key.quota.allowed_models.is_empty()
            && !named_key
                .quota
                .allowed_models
                .iter()
                .any(|m| m.eq_ignore_ascii_case(model_to_check))
        {
            return Err(crate::quota::QuotaViolation::ModelForbidden {
                client_name: named_key.name.clone(),
                model: model_to_check.to_owned(),
            }
            .into_api_error());
        }
        if let Some(token_cap) = named_key.quota.max_tokens_per_request {
            max_tokens = max_tokens.min(token_cap);
        }
        let reservation = self
            .quota_tracker
            .reserve_budget(named_key, prompt_tokens.max(1), max_tokens)
            .map_err(crate::quota::QuotaViolation::into_api_error)?;
        Ok((max_tokens, Some(reservation)))
    }

    /// Construct a new [`AppState`] backed by [`crate::inference::RuntimeBackend`] and an active [`flm_runtime::Runtime`] (`FLM-SERVE-1`, `L76.F.6`).
    #[cfg(not(target_arch = "wasm32"))]
    #[must_use]
    pub fn from_runtime(runtime: Arc<flm_runtime::Runtime>, mut config: ServeConfig) -> Self {
        if config.max_prompt_tokens == crate::config::DEFAULT_MAX_PROMPT_TOKENS {
            let engine = runtime.engine();
            let kv_cap = engine
                .policy
                .kv_pages
                .max_pages()
                .saturating_mul(engine.policy.kv_pages.tokens_per_page())
                .min(engine.model.config.max_position_embeddings);
            if kv_cap > config.max_prompt_tokens {
                config.max_prompt_tokens = kv_cap;
            }
        }
        let rt_backend = Arc::new(crate::inference::RuntimeBackend::new(Arc::clone(&runtime)));
        let cloned_backend = Arc::clone(&rt_backend);
        let backend: Arc<dyn InferenceBackend> = cloned_backend;
        let mut state = Self::new(backend, config).with_runtime(runtime);
        state.runtime_backend = Some(rt_backend);
        state
    }

    /// Obtain a weak handle to this server instance's [`crate::api::llamacpp::router_lifecycle::StateRouterLifecycleHub`].
    #[cfg(not(target_arch = "wasm32"))]
    #[must_use]
    pub fn router_lifecycle_hub_weak(
        &self,
    ) -> std::sync::Weak<Mutex<crate::api::llamacpp::router_lifecycle::StateRouterLifecycleHub>>
    {
        Arc::downgrade(&self.router_lifecycle_hub)
    }

    /// Reserve active in-flight KV cache bytes for `prompt_tokens` via an RAII guard (`L174.D.1`).
    #[must_use]
    pub fn reserve_active_kv_tokens(
        self: &Arc<Self>,
        prompt_tokens: usize,
    ) -> ActiveKvReservationGuard {
        let bytes = match u64::try_from(prompt_tokens) {
            Ok(count) => count.saturating_mul(KV_BYTES_PER_ACTIVE_TOKEN),
            Err(err) => {
                tracing::debug!(error = %err, "prompt_tokens u64 conversion overflow in reserve_active_kv_tokens");
                0
            }
        };
        self.reserve_active_kv_bytes(bytes)
    }

    /// Reserve `bytes` of active in-flight KV cache memory via an RAII guard (`L174.D.1`).
    #[must_use]
    pub fn reserve_active_kv_bytes(self: &Arc<Self>, bytes: u64) -> ActiveKvReservationGuard {
        if bytes > 0 {
            self.active_kv_used_bytes.fetch_add(bytes, Ordering::AcqRel);
        }
        ActiveKvReservationGuard {
            state: Arc::clone(self),
            reserved_bytes: bytes,
        }
    }

    /// Attach an active [`flm_runtime::Runtime`] to this server instance (`L76.C.3`).
    #[cfg(not(target_arch = "wasm32"))]
    #[must_use]
    pub fn with_runtime(mut self, runtime: Arc<flm_runtime::Runtime>) -> Self {
        self.lora_manager = Arc::clone(runtime.lora_manager());
        self.flight_recorder = Arc::clone(runtime.flight_recorder());
        self.runtime = Some(runtime);
        self
    }

    /// Attach a [`crate::cluster_pool::ClusterPeerPool`] to this server instance (`L162.B.1`).
    #[cfg(not(target_arch = "wasm32"))]
    #[must_use]
    pub fn with_cluster_pool(
        mut self,
        cluster_pool: Arc<crate::cluster_pool::ClusterPeerPool>,
    ) -> Self {
        self.cluster_pool = cluster_pool;
        self
    }

    /// Borrow the active [`crate::cluster_pool::ClusterPeerPool`] (`L162.B.1`).
    #[cfg(not(target_arch = "wasm32"))]
    #[must_use]
    pub const fn cluster_pool(&self) -> &Arc<crate::cluster_pool::ClusterPeerPool> {
        &self.cluster_pool
    }

    /// Attach a persisted [`flm_chat::ChatApp`] store so trajectory and session routes are served.
    #[must_use]
    pub fn with_trajectory_store(mut self, app: Arc<flm_chat::ChatApp>) -> Self {
        self.trajectory_store = TrajectoryStoreAttachment::Attached(app);
        self
    }

    /// Mount a [`flm_audio::LiquidCodecDecoder`] for `/v1/audio/speech` and chat audio output.
    #[must_use]
    pub fn with_liquid_codec_decoder(
        mut self,
        decoder: Arc<flm_audio::LiquidCodecDecoder>,
    ) -> Self {
        self.liquid_codec_decoder = Some(decoder);
        self
    }

    /// Mount a [`flm_audio::Qwen3TtsCodecDecoder`] for `/v1/audio/speech` and chat audio output.
    #[must_use]
    pub fn with_qwen3_tts_decoder(mut self, decoder: Arc<flm_audio::Qwen3TtsCodecDecoder>) -> Self {
        self.qwen3_tts_decoder = Some(decoder);
        self
    }

    /// Mount a [`flm_audio::PocketTtsModel`] for `/v1/audio/speech` and chat audio output.
    #[must_use]
    pub fn with_pocket_tts_model(mut self, model: Arc<flm_audio::PocketTtsModel>) -> Self {
        self.pocket_tts_model = Some(model);
        self
    }

    /// Mount an [`flm_model::vision::ImageGeneratorBackend`] for `/v1/images/*` and chat image output.
    #[cfg(not(target_arch = "wasm32"))]
    #[must_use]
    pub fn with_image_generator(
        mut self,
        generator: Arc<dyn flm_model::vision::ImageGeneratorBackend>,
    ) -> Self {
        self.image_generator = Some(generator);
        self
    }

    /// Mount an [`flm_model::vision::VqImageTokenDecoder`] for discrete visual-token chat image output.
    #[cfg(not(target_arch = "wasm32"))]
    #[must_use]
    pub fn with_vq_image_decoder(
        mut self,
        decoder: Arc<flm_model::vision::VqImageTokenDecoder>,
    ) -> Self {
        self.vq_image_decoder = Some(decoder);
        self
    }

    /// Mount a loaded [`crate::multimodal_loaders::LoadedTtsCodec`] (`--tts-model`) onto this state (`L208.B`).
    #[cfg(not(target_arch = "wasm32"))]
    #[must_use]
    pub fn with_loaded_tts_codec(
        mut self,
        codec: crate::multimodal_loaders::LoadedTtsCodec,
    ) -> Self {
        match codec {
            crate::multimodal_loaders::LoadedTtsCodec::Liquid(dec) => {
                self.liquid_codec_decoder = Some(dec);
            }
            crate::multimodal_loaders::LoadedTtsCodec::Qwen3Tts(dec) => {
                self.qwen3_tts_decoder = Some(dec);
            }
            crate::multimodal_loaders::LoadedTtsCodec::PocketTts(model) => {
                self.pocket_tts_model = Some(model);
            }
        }
        self
    }

    /// Mount a loaded [`crate::multimodal_loaders::LoadedImageModel`] (`--image-model`) onto this state (`L208.B`).
    #[cfg(not(target_arch = "wasm32"))]
    #[must_use]
    pub fn with_loaded_image_model(
        mut self,
        model: crate::multimodal_loaders::LoadedImageModel,
    ) -> Self {
        match model {
            crate::multimodal_loaders::LoadedImageModel::Generator(generator) => {
                self.image_generator = Some(generator);
            }
            crate::multimodal_loaders::LoadedImageModel::VqDecoder(vq) => {
                self.vq_image_decoder = Some(vq);
            }
        }
        self
    }

    /// Resolve the concrete [`InferenceBackend`] serving `requested_model`, triggering LRU model
    /// switching on multi-model servers when needed (`L208.B`).
    ///
    /// # Errors
    /// Returns [`crate::error::ApiError`] if the requested model is unknown or fails to load.
    pub fn resolve_backend_for_model(
        &self,
        requested_model: Option<&str>,
    ) -> Result<Arc<dyn InferenceBackend>, crate::error::ApiError> {
        match self.backend.resolve_backend_for_request(requested_model)? {
            Some(resolved) => Ok(resolved),
            None => Ok(Arc::clone(&self.backend)),
        }
    }

    /// Borrow the pre-resolved authentication [`crate::auth_keys::ApiKeyRing`].
    ///
    /// # Errors
    /// Returns a reference to [`crate::error::ConfigError`] if the configured key specifications were invalid.
    pub const fn key_ring(
        &self,
    ) -> Result<&crate::auth_keys::ApiKeyRing, &crate::error::ConfigError> {
        self.cached_key_ring.as_ref()
    }

    /// Check if the server is currently shutting down.
    #[must_use]
    pub fn is_shutting_down(&self) -> bool {
        self.shutdown.load(Ordering::Relaxed)
    }

    /// Mark the server state as shutting down.
    pub fn trigger_shutdown(&self) {
        self.shutdown.store(true, Ordering::SeqCst);
    }

    /// Return whether inference execution is currently active on the slot.
    #[must_use]
    pub fn is_inference_active(&self) -> bool {
        match self.inference_lock.try_lock() {
            Ok(guard) => {
                drop(guard);
                false
            }
            Err(std::sync::TryLockError::WouldBlock) => true,
            Err(std::sync::TryLockError::Poisoned(e)) => {
                tracing::warn!("Inference lock is poisoned: {e}");
                true
            }
        }
    }

    /// Return the current number of active requests being handled.
    #[must_use]
    pub fn active_requests_count(&self) -> usize {
        match usize::try_from(self.active_requests.load(Ordering::Relaxed)) {
            Ok(count) => count,
            Err(e) => {
                tracing::warn!("Failed to convert active requests count to usize: {e}");
                0
            }
        }
    }

    /// Return the current request queue depth across [`InferenceBackend`] and [`flm_runtime::Runtime`] (`FLM-SERVE-1`, `L76.F.6`).
    #[must_use]
    pub fn queue_depth(&self) -> usize {
        let backend_depth = self.backend.queue_depth();
        #[cfg(not(target_arch = "wasm32"))]
        let rt_depth = self.runtime.as_ref().map_or(0, |rt| {
            rt.in_flight_count()
                .saturating_add(rt.prefill_admission_stats().queued_requests)
        });
        #[cfg(target_arch = "wasm32")]
        let rt_depth = 0;
        backend_depth.max(rt_depth)
    }
}
