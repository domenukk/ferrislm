//! `WebLocalBackend` implementing [`InferenceBackend`] for in-browser execution (`L66.4`, `L67.3.1`, `L67.5.2`).
//!
//! There is no toy or fallback generation path in this module: a backend that has not been given
//! a real [`Engine`] and [`Tokenizer`] refuses to generate with
//! [`WebError::EngineNotInitialised`] instead of returning fabricated text.

mod governor;
mod opfs_loader;
mod session_cache;
mod strata_http;
mod strata_web;
pub(crate) mod stream_parser;

use std::{
    collections::VecDeque,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
    },
};

use flm_agent::{
    BackendCaps, ExecutionPath, GenerateFuture, GenerateRequest, GenerationHandle,
    InferenceBackend, NextEventFuture, ParserDialect, TokenCount, TokenEvent, ToolCallDelta,
};
use flm_engine::{Engine, GovernedAsyncGenerateRequest, SamplingOptions, YieldBudget};
use flm_tokenizer::Tokenizer;
use gpu_compute::wgpu::{WgpuDevice, WgpuDeviceOptions};
pub use opfs_loader::{
    OpfsStrataLatentDenseKind, OpfsStrataPackHandles, load_engine_from_opfs,
    load_engine_from_opfs_with_multiplexer, open_strata_pack_from_opfs,
    open_strata_pack_from_opfs_with_multiplexer,
};
use session_cache::{
    CachedWebSession, MAX_CACHED_WEB_SESSIONS, PreparedWebSession, WebMediaCheckinMeta,
    checkin_session, max_cached_web_sessions, prepare_session_and_prompt_ids,
};
pub use stream_parser::{WebStreamTokenParser, prompt_ends_with_open_thought_tag};

use crate::{
    error::{EngineComponent, Result, WebError},
    memory_budget::{
        OpfsLoadBreadcrumbSettlement, active_browser_memory_policy, arm_opfs_load_death_breadcrumb,
        restore_or_disarm_opfs_load_death_breadcrumb, settle_opfs_load_death_breadcrumb,
    },
    prompt_media::{PreparedWebMultimodalPrompt, prepare_inline_multimodal_prompt},
    storage::{OpfsHandleMultiplexer, shared_worker_opfs_multiplexer},
    verified_dir::VerifiedOpfsModelDir,
};
pub use crate::{
    prompt_media::{
        collect_prompt_text_for_model, collect_prompt_text_for_model_with_tools,
        collect_prompt_text_for_model_with_tools_and_thinking, extract_media_slots_from_messages,
        prefill_attached_media_slots_if_any,
    },
    verified_dir::OpfsCheckpointFormat,
};

/// Default maximum context length supported by the WebGPU backend.
pub const DEFAULT_WEB_MAX_CONTEXT_LENGTH: u32 = 4096;

/// Token budget used when a request does not state one (`L173`).
pub const DEFAULT_GENERATION_TOKEN_BUDGET: usize = 2048;

/// Smallest token budget a request may ask for.
pub const MIN_GENERATION_TOKEN_BUDGET: usize = 1;

/// Largest token budget a single browser request may ask for (`L85.D.3`).
pub const MAX_GENERATION_TOKEN_BUDGET: usize = DEFAULT_WEB_MAX_CONTEXT_LENGTH as usize;

/// Capabilities reported by every `WebLocalBackend` instance.
const fn web_backend_caps() -> BackendCaps {
    BackendCaps {
        supports_reasoning: true,
        supports_tools: true,
        max_context_length: TokenCount::new(DEFAULT_WEB_MAX_CONTEXT_LENGTH),
        execution_path: ExecutionPath::WebGpu,
    }
}

/// Initial GPU KV capacity reserved for the single pre-warmed session on OPFS model load.
const INITIAL_WARM_SESSION_GPU_TOKENS: usize = 64;

/// Scratch byte capacity reserved for single-token UTF-8 decoding during generation.
const TOKEN_DECODE_SCRATCH_CAPACITY_BYTES: usize = 32;

/// Native FLM architecture name whose prompt templates manage BOS tokens directly.
const ARCH_FLM_FOR_CAUSAL_LM: &str = "FlmForCausalLM";

/// Tensor error substring indicating generation hit the checkpoint's maximum context length.
const MAX_POS_EMBEDDINGS_ERR_SUBSTR: &str = "reaches or exceeds maximum position embeddings";

/// Top-K cutoff representing deterministic single-candidate argmax selection.
const GREEDY_TOP_K_CUTOFF: usize = 1;

#[cfg(target_arch = "wasm32")]
fn wasm_entropy_seed() -> u64 {
    use std::sync::atomic::AtomicU64;

    const SPLITMIX_INCREMENT: u64 = 0x9E37_79B9_7F4A_7C15;
    const SPLITMIX_MUL_A: u64 = 0xBF58_476D_1CE4_E5B9;
    const SPLITMIX_MUL_B: u64 = 0x94D0_49BB_1331_11EB;
    const SPLITMIX_SHIFT_A: u32 = 30;
    const SPLITMIX_SHIFT_B: u32 = 27;
    const SPLITMIX_SHIFT_C: u32 = 31;
    const HIGH_HALF_SHIFT: u32 = 32;

    static REQUEST_SEED_SEQ: AtomicU64 = AtomicU64::new(1);

    let seq = REQUEST_SEED_SEQ.fetch_add(1, Ordering::Relaxed);
    let r0 = js_sys::Math::random().to_bits();
    let r1 = js_sys::Math::random()
        .to_bits()
        .rotate_left(HIGH_HALF_SHIFT);
    let now_bits = js_sys::Date::now().to_bits();
    let mut z = (r0 ^ r1 ^ now_bits).wrapping_add(seq.wrapping_mul(SPLITMIX_INCREMENT));
    z = (z ^ (z >> SPLITMIX_SHIFT_A)).wrapping_mul(SPLITMIX_MUL_A);
    z = (z ^ (z >> SPLITMIX_SHIFT_B)).wrapping_mul(SPLITMIX_MUL_B);
    z ^ (z >> SPLITMIX_SHIFT_C)
}

#[must_use]
pub(crate) fn resolve_sampling_options(
    default_gen_config: &flm_common::GenerationConfig,
    req: &GenerateRequest,
) -> SamplingOptions {
    let base = SamplingOptions::from_generation_config(
        default_gen_config,
        req.seed,
        req.temperature <= 0.0,
    );
    let top_k = req.top_k.or_else(|| base.top_k.filter(|&k| k > 0));
    let is_greedy = base.greedy || top_k == Some(GREEDY_TOP_K_CUTOFF);
    #[cfg(target_arch = "wasm32")]
    let seed = req.seed.or_else(|| (!is_greedy).then(wasm_entropy_seed));
    #[cfg(not(target_arch = "wasm32"))]
    let seed = req.seed;
    SamplingOptions {
        temperature: if is_greedy { 0.0 } else { req.temperature },
        top_p: Some(req.top_p),
        top_k,
        min_p: req.min_p,
        typical_p: base.typical_p,
        repetition_penalty: req.repetition_penalty.or(base.repetition_penalty),
        mirostat_v2: base.mirostat_v2,
        seed,
        greedy: is_greedy,
    }
}

/// Clamp the requested token budget into the range this backend accepts.
///
/// # Errors
/// Returns [`WebError::TokenBudgetUnrepresentable`] if the request asks for a count that does not
/// fit a `usize` on this target.
fn generation_token_budget(max_tokens: Option<TokenCount>) -> Result<usize> {
    let Some(count) = max_tokens else {
        return Ok(DEFAULT_GENERATION_TOKEN_BUDGET);
    };
    let requested = count.get();
    let budget = usize::try_from(requested)
        .map_err(|_err| WebError::TokenBudgetUnrepresentable { requested })?;
    Ok(budget.clamp(MIN_GENERATION_TOKEN_BUDGET, MAX_GENERATION_TOKEN_BUDGET))
}

struct EncodedWebPrompt {
    text_prompt_ids: Vec<u32>,
    token_budget: usize,
    initial_thinking: bool,
    opened_think_pair: Option<usize>,
    mm_prompt: Option<PreparedWebMultimodalPrompt>,
}

struct GenerationFinalizeState<'a> {
    session_id: Option<&'a flm_agent::types::SessionId>,
    session: Box<flm_engine::SessionState>,
    checkin_meta: WebMediaCheckinMeta,
    stopped_by_caller: bool,
    stream_parser: WebStreamTokenParser,
    buffered_events: Option<VecDeque<TokenEvent>>,
}

/// `WebLocalBackend` for in-browser inference over WebGPU (`flm_engine::Engine` or `StrataEngine`) and OPFS (`L67.3.1`, `L191.C`).
#[derive(Clone)]
pub struct WebLocalBackend {
    caps: BackendCaps,
    device: Option<Arc<WgpuDevice>>,
    engine: Option<Arc<Engine>>,
    strata: Option<Arc<strata_web::StrataWebRuntime>>,
    tokenizer: Option<Arc<dyn Tokenizer>>,
    sessions: Option<Arc<Mutex<VecDeque<CachedWebSession>>>>,
    gen_gate: Option<Arc<tokio::sync::Mutex<()>>>,
}

impl core::fmt::Debug for WebLocalBackend {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("WebLocalBackend")
            .field("caps", &self.caps)
            .field("has_device", &self.device.is_some())
            .field("has_engine", &self.engine.is_some())
            .field("has_strata", &self.strata.is_some())
            .field("has_tokenizer", &self.tokenizer.is_some())
            .field("has_sessions", &self.sessions.is_some())
            .field("has_gen_gate", &self.gen_gate.is_some())
            .finish()
    }
}

/// Conversion trait into an `Arc<dyn Tokenizer>`.
///
/// Allows [`WebLocalBackend::from_engine`] and [`WebLocalBackend::with_engine_and_tokenizer`]
/// to accept either `Arc<dyn Tokenizer>` or a concrete `Arc<T>`.
pub trait IntoDynTokenizer {
    /// Convert into an `Arc<dyn Tokenizer>`.
    fn into_dyn_tokenizer(self) -> Arc<dyn Tokenizer>;
}

impl IntoDynTokenizer for Arc<dyn Tokenizer> {
    fn into_dyn_tokenizer(self) -> Arc<dyn Tokenizer> {
        self
    }
}

impl<T: Tokenizer + 'static> IntoDynTokenizer for Arc<T> {
    fn into_dyn_tokenizer(self) -> Arc<dyn Tokenizer> {
        self
    }
}

fn flush_trailing_stream_events<F>(
    stream_parser: &mut WebStreamTokenParser,
    mut events: Option<&mut VecDeque<TokenEvent>>,
    stopped_by_caller: bool,
    on_token: &mut F,
) where
    F: FnMut(TokenEvent) -> bool,
{
    if stopped_by_caller {
        return;
    }
    for ev in stream_parser.finish() {
        if let Some(buf) = events.as_deref_mut() {
            buf.push_back(ev.clone());
        }
        if !on_token(ev) {
            break;
        }
    }
}

impl WebLocalBackend {
    /// Create a `WebLocalBackend` with neither device nor engine; generation fails loudly.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            caps: web_backend_caps(),
            device: None,
            engine: None,
            strata: None,
            tokenizer: None,
            sessions: None,
            gen_gate: None,
        }
    }

    /// Create an unloaded `WebLocalBackend` (alias for `new`).
    #[must_use]
    pub const fn new_unloaded() -> Self {
        Self::new()
    }

    /// Construct `WebLocalBackend` with a pre-initialized [`WgpuDevice`] but no model loaded.
    #[must_use]
    pub const fn with_device(device: Arc<WgpuDevice>) -> Self {
        Self {
            caps: web_backend_caps(),
            device: Some(device),
            engine: None,
            strata: None,
            tokenizer: None,
            sessions: None,
            gen_gate: None,
        }
    }

    /// Construct `WebLocalBackend` from a loaded [`Engine`] and [`Tokenizer`] (`L67.3.1`).
    #[must_use]
    pub fn from_engine<T: IntoDynTokenizer>(engine: Arc<Engine>, tokenizer: T) -> Self {
        let mut caps = web_backend_caps();
        let limit_u32 = match u32::try_from(engine.model.config.max_position_embeddings).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => u32::MAX,
        };
        if limit_u32 > 0 {
            caps.max_context_length = TokenCount::new(limit_u32);
        }
        Self {
            caps,
            device: None,
            engine: Some(engine),
            strata: None,
            tokenizer: Some(tokenizer.into_dyn_tokenizer()),
            sessions: Some(Arc::new(Mutex::new(VecDeque::with_capacity(
                MAX_CACHED_WEB_SESSIONS,
            )))),
            gen_gate: Some(Arc::new(tokio::sync::Mutex::new(()))),
        }
    }

    /// Construct `WebLocalBackend` from a WebGPU device, loaded [`Engine`], and [`Tokenizer`] (`L67.2.5`).
    #[must_use]
    pub fn with_engine_and_tokenizer<T: IntoDynTokenizer>(
        device: Arc<WgpuDevice>,
        engine: Arc<Engine>,
        tokenizer: T,
    ) -> Self {
        let mut caps = web_backend_caps();
        let limit_u32 = match u32::try_from(engine.model.config.max_position_embeddings).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => u32::MAX,
        };
        if limit_u32 > 0 {
            caps.max_context_length = TokenCount::new(limit_u32);
        }
        Self {
            caps,
            device: Some(device),
            engine: Some(engine),
            strata: None,
            tokenizer: Some(tokenizer.into_dyn_tokenizer()),
            sessions: Some(Arc::new(Mutex::new(VecDeque::with_capacity(
                MAX_CACHED_WEB_SESSIONS,
            )))),
            gen_gate: Some(Arc::new(tokio::sync::Mutex::new(()))),
        }
    }

    /// Update the maximum context length advertised by [`BackendCaps`] in place without cloning (`L181.C`).
    pub fn set_max_context_length(&mut self, max_context_length: Option<usize>) {
        if let Some(limit) = max_context_length
            && let Ok(limit_u32) = u32::try_from(limit)
            && limit_u32 > 0
        {
            self.caps.max_context_length = TokenCount::new(limit_u32);
        }
    }

    /// Override the maximum context length advertised by [`BackendCaps`] (`L85.D.3`).
    #[must_use]
    pub fn with_max_context_length(mut self, max_context_length: Option<usize>) -> Self {
        self.set_max_context_length(max_context_length);
        self
    }

    /// Load a `WebLocalBackend` (`SafeTensors` or `GGUF`) from a [`VerifiedOpfsModelDir`] and [`WgpuDevice`] (`L66.4`, `L67.3.1`, `L191.B`).
    ///
    /// # Errors
    /// Returns [`WebError`] if loading checkpoint shards, metadata, or tokenizer from OPFS fails.
    #[cfg_attr(
        target_arch = "wasm32",
        expect(
            clippy::future_not_send,
            reason = "JsFuture is not Send on wasm32 single-threaded runtime"
        )
    )]
    pub async fn from_verified_opfs_dir(
        dir: &VerifiedOpfsModelDir,
        device: Arc<WgpuDevice>,
    ) -> Result<Self> {
        let mux = shared_worker_opfs_multiplexer();
        Self::from_verified_opfs_dir_with_multiplexer(dir, device, &mux).await
    }

    fn caps_with_context_len(ctx_len: usize) -> BackendCaps {
        let mut caps = web_backend_caps();
        let limit_u32 = match u32::try_from(ctx_len) {
            Ok(val) => val,
            Err(err) => {
                tracing::warn!(error = %err, "Context length exceeded u32::MAX");
                u32::MAX
            }
        };
        if limit_u32 > 0 {
            caps.max_context_length = TokenCount::new(limit_u32);
        }
        caps
    }

    fn from_strata_runtime(
        device: Arc<WgpuDevice>,
        (strata_rt, tokenizer, ctx_len): (
            Arc<strata_web::StrataWebRuntime>,
            Arc<dyn Tokenizer>,
            usize,
        ),
    ) -> Self {
        Self {
            caps: Self::caps_with_context_len(ctx_len),
            device: Some(device),
            engine: None,
            strata: Some(strata_rt),
            tokenizer: Some(tokenizer),
            sessions: None,
            gen_gate: Some(Arc::new(tokio::sync::Mutex::new(()))),
        }
    }

    /// Mount a remote HTTP/HTTPS Strata pack directly over HTTP `Range` (`206 Partial Content`)
    /// with zero OPFS storage (`L191.C` remote streaming).
    ///
    /// # Errors
    /// Returns [`WebError`] if remote pack metadata or HTTP `Range` endpoints fail validation.
    pub fn from_remote_http_strata_url(base_url: &str, device: Arc<WgpuDevice>) -> Result<Self> {
        #[cfg(target_arch = "wasm32")]
        crate::memory_budget::report_browser_memory_to_planner();
        let loaded =
            strata_http::load_strata_web_runtime_from_http_url(base_url, Arc::clone(&device))?;
        Ok(Self::from_strata_runtime(device, loaded))
    }

    /// Load a `WebLocalBackend` (`SafeTensors`, `GGUF`, or `StrataPack`) from a
    /// [`VerifiedOpfsModelDir`] through an explicit [`OpfsHandleMultiplexer`] (`L181.C`, `L191.B`).
    ///
    /// # Errors
    /// Returns [`WebError`] if loading checkpoint shards, metadata, or tokenizer from OPFS fails.
    #[cfg_attr(
        target_arch = "wasm32",
        expect(
            clippy::future_not_send,
            reason = "JsFuture is not Send on wasm32 single-threaded runtime"
        )
    )]
    pub async fn from_verified_opfs_dir_with_multiplexer(
        dir: &VerifiedOpfsModelDir,
        device: Arc<WgpuDevice>,
        multiplexer: &Arc<OpfsHandleMultiplexer>,
    ) -> Result<Self> {
        if dir.checkpoint_format()? == OpfsCheckpointFormat::StrataPack {
            let prior = arm_opfs_load_death_breadcrumb(
                multiplexer,
                dir.directory_name(),
                active_browser_memory_policy(),
            )
            .await?;
            let load_res = strata_web::load_strata_web_runtime_from_opfs(
                dir,
                Arc::clone(&device),
                multiplexer,
            )
            .await;
            if let OpfsLoadBreadcrumbSettlement::Settle(target) =
                settle_opfs_load_death_breadcrumb(prior.as_ref(), &load_res)
            {
                restore_or_disarm_opfs_load_death_breadcrumb(multiplexer, target).await;
            }
            return Ok(Self::from_strata_runtime(device, load_res?));
        }
        let (engine, tokenizer) =
            load_engine_from_opfs_with_multiplexer(dir, Arc::clone(&device), multiplexer).await?;
        let mut initial_sessions = VecDeque::with_capacity(max_cached_web_sessions());
        let mut warm_sess = engine
            .create_session()
            .map_err(|err| WebError::Engine(format!("Engine::create_session failed: {err}")))?;
        warm_sess
            .ensure_gpu_capacity(&engine.model, INITIAL_WARM_SESSION_GPU_TOKENS)
            .map_err(|err| WebError::Engine(format!("ensure_gpu_capacity failed: {err}")))?;
        initial_sessions.push_back(CachedWebSession {
            session_id: None,
            prefilled_media_digests: Vec::new(),
            prefilled_media_static_ids: Vec::new(),
            prefilled_media_prefix_tokens: Vec::new(),
            state: warm_sess,
        });
        let caps = Self::caps_with_context_len(engine.model.config.max_position_embeddings);
        Ok(Self {
            caps,
            device: Some(device),
            engine: Some(engine),
            strata: None,
            tokenizer: Some(tokenizer),
            sessions: Some(Arc::new(Mutex::new(initial_sessions))),
            gen_gate: Some(Arc::new(tokio::sync::Mutex::new(()))),
        })
    }

    /// Returns `true` once a real engine and tokenizer are loaded.
    #[must_use]
    pub const fn is_loaded(&self) -> bool {
        (self.engine.is_some() || self.strata.is_some()) && self.tokenizer.is_some()
    }

    /// Access the underlying WebGPU device, if initialized.
    #[must_use]
    pub const fn device(&self) -> Option<&Arc<WgpuDevice>> {
        self.device.as_ref()
    }

    /// Return the loaded [`Engine`], if any (`L67.5.4`).
    #[must_use]
    pub const fn engine(&self) -> Option<&Arc<Engine>> {
        self.engine.as_ref()
    }

    /// Return the loaded [`Tokenizer`], if any (`L67.5.4`).
    #[must_use]
    pub const fn tokenizer(&self) -> Option<&Arc<dyn Tokenizer>> {
        self.tokenizer.as_ref()
    }

    /// Returns the number of cached warm sessions currently retained.
    #[must_use]
    pub fn cached_sessions_count(&self) -> usize {
        if let Some(strata) = &self.strata {
            return usize::from(strata.has_cached_session());
        }
        self.sessions.as_ref().map_or(0, |s| match s.lock() {
            Ok(guard) => guard.len(),
            Err(poisoned) => poisoned.into_inner().len(),
        })
    }

    /// Return the live Tier-2 positional-read RAM bundle cache telemetry snapshot, if active (`L185.C`).
    #[must_use]
    pub fn pread_cache_stats(&self) -> Option<flm_stream::PreadBundleCacheStats> {
        self.engine.as_ref()?.pread_cache_stats()
    }

    /// Cumulative WebGPU compute kernel dispatches recorded by an active Strata runtime (`L191.C`).
    #[must_use]
    pub fn gpu_dispatch_count(&self) -> u64 {
        self.strata
            .as_ref()
            .map_or(0, |s| s.engine.gpu_dispatch_count())
    }

    /// Reclaim all transient GPU caches (including bind groups) when unloading a model.
    pub fn reclaim_transient_caches(&self) {
        if let Some(ref engine) = self.engine {
            engine.model.context.reclaim_transient_caches();
        } else if let Some(ref device) = self.device {
            gpu_compute::ComputeDevice::reclaim_transient_caches(device.as_ref());
        }
    }

    /// Acquire or initialize the WebGPU compute device.
    ///
    /// # Errors
    /// Returns [`WebError::Capability`] if WebGPU device initialization fails.
    pub async fn get_or_init_device(&self) -> Result<Arc<WgpuDevice>> {
        #[cfg(target_arch = "wasm32")]
        if flm_common::sys_mem::host_reported_memory().is_none() {
            crate::memory_budget::report_browser_memory_to_planner();
        }
        if let Some(dev) = &self.device {
            return Ok(Arc::clone(dev));
        }
        let dev = WgpuDevice::new_async(WgpuDeviceOptions::default())
            .await
            .map_err(|err| WebError::Capability(format!("WebGPU device unavailable: {err}")))?;
        Ok(Arc::new(dev))
    }

    /// Execute autoregressive generation using [`Engine::generate_async`] and [`Tokenizer`] (`L67.3.1`).
    ///
    /// # Errors
    /// Returns [`WebError::EngineNotInitialised`] if no engine or tokenizer was loaded,
    /// [`WebError::EmptyPrompt`] if the request carries no text, and [`WebError::Engine`] if the
    /// WebGPU decode loop or the tokenizer fails.
    pub async fn execute_generation_pipeline(
        &self,
        req: &GenerateRequest,
    ) -> Result<WebGenerationHandle> {
        let mut budget = YieldBudget::default_budget();
        self.execute_generation_pipeline_with_budget(req, &mut budget, |_, _| true)
            .await
    }

    /// Execute autoregressive generation enforcing a cooperative [`YieldBudget`] and reporting prefill progress (`L67.2.5`).
    ///
    /// # Errors
    /// Returns [`WebError::EngineNotInitialised`] if no engine or tokenizer was loaded,
    /// [`WebError::EmptyPrompt`] if the request carries no text, and [`WebError::Engine`] if the
    /// WebGPU decode loop or the tokenizer fails.
    pub async fn execute_generation_pipeline_with_budget<P>(
        &self,
        req: &GenerateRequest,
        budget: &mut YieldBudget,
        on_progress: P,
    ) -> Result<WebGenerationHandle>
    where
        P: FnMut(usize, usize) -> bool,
    {
        self.execute_generation_pipeline_with_streaming(req, budget, on_progress, |_ev| true)
            .await
    }

    /// Execute autoregressive generation with cooperative [`YieldBudget`], prefill progress reporting,
    /// and real-time token streaming callback (`L67.2.5`).
    ///
    /// # Errors
    /// Returns [`WebError::EngineNotInitialised`] if no engine or tokenizer was loaded,
    /// [`WebError::EmptyPrompt`] if the request carries no text, and [`WebError::Engine`] if the
    /// WebGPU decode loop or the tokenizer fails.
    pub async fn execute_generation_pipeline_with_streaming<P, T>(
        &self,
        req: &GenerateRequest,
        budget: &mut YieldBudget,
        on_progress: P,
        on_token: T,
    ) -> Result<WebGenerationHandle>
    where
        P: FnMut(usize, usize) -> bool,
        T: FnMut(TokenEvent) -> bool,
    {
        self.run_generation_pipeline(req, budget, true, on_progress, on_token)
            .await
    }

    /// Execute autoregressive generation delivering every [`TokenEvent`] directly to `on_token`
    /// without cloning tokens into a secondary replay `VecDeque` (`L181.C`).
    ///
    /// # Errors
    /// Returns [`WebError`] on missing engine/tokenizer, empty prompt, or generation failure.
    pub async fn execute_generation_pipeline_streaming_unbuffered<P, T>(
        &self,
        req: &GenerateRequest,
        budget: &mut YieldBudget,
        on_progress: P,
        on_token: T,
    ) -> Result<WebGenerationHandle>
    where
        P: FnMut(usize, usize) -> bool,
        T: FnMut(TokenEvent) -> bool,
    {
        self.run_generation_pipeline(req, budget, false, on_progress, on_token)
            .await
    }

    fn is_native_flm_arch(engine: &Engine) -> bool {
        engine
            .model
            .config
            .architectures
            .iter()
            .any(|arch| arch == ARCH_FLM_FOR_CAUSAL_LM)
    }

    fn resolve_engine_model_type(engine: &Engine) -> Option<&str> {
        let is_native = Self::is_native_flm_arch(engine);
        engine
            .model
            .config
            .model_type
            .as_deref()
            .or_else(|| (!is_native).then(|| engine.model.spec().arch.as_str()))
    }

    fn encode_generation_prompt(
        engine: &Engine,
        tokenizer: &dyn Tokenizer,
        req: &GenerateRequest,
    ) -> Result<EncodedWebPrompt> {
        let is_native_flm_arch = Self::is_native_flm_arch(engine);
        let effective_model_type = Self::resolve_engine_model_type(engine);
        let mut token_budget = generation_token_budget(req.max_tokens)?;
        if let Some(cfg_max) = engine.default_gen_config.max_new_tokens.filter(|&m| m > 0) {
            token_budget = token_budget.min(cfg_max);
        }
        if let Some(mm_prompt) = prepare_inline_multimodal_prompt(
            engine,
            tokenizer,
            &req.messages,
            effective_model_type,
            &req.tools,
            req.enable_thinking,
            !is_native_flm_arch,
        )? {
            let initial_thinking = mm_prompt.initial_thinking;
            let opened_think_pair = mm_prompt.opened_think_pair;
            return Ok(EncodedWebPrompt {
                text_prompt_ids: Vec::new(),
                token_budget,
                initial_thinking,
                opened_think_pair,
                mm_prompt: Some(mm_prompt),
            });
        }
        let prompt_text = collect_prompt_text_for_model_with_tools_and_thinking(
            &req.messages,
            effective_model_type,
            &req.tools,
            req.enable_thinking,
        )?;
        let prompt_ids = tokenizer
            .encode(&prompt_text, !is_native_flm_arch)
            .map_err(|err| WebError::Engine(format!("Tokenizer encode error: {err}")))?;
        if prompt_ids.is_empty() {
            return Err(WebError::EmptyTokenization {
                prompt_chars: prompt_text.chars().count(),
            });
        }
        let initial_thinking = prompt_ends_with_open_thought_tag(&prompt_text);
        let opened_think_pair = flm_engine::think_pair_opened_by_prompt_tail(&prompt_text);
        Ok(EncodedWebPrompt {
            text_prompt_ids: prompt_ids,
            token_budget,
            initial_thinking,
            opened_think_pair,
            mm_prompt: None,
        })
    }

    async fn run_generation_pipeline<P, T>(
        &self,
        req: &GenerateRequest,
        budget: &mut YieldBudget,
        buffer_events: bool,
        on_progress: P,
        mut on_token: T,
    ) -> Result<WebGenerationHandle>
    where
        P: FnMut(usize, usize) -> bool,
        T: FnMut(TokenEvent) -> bool,
    {
        if let Some(strata) = &self.strata {
            let tokenizer = self
                .tokenizer
                .as_ref()
                .ok_or(WebError::EngineNotInitialised {
                    missing: EngineComponent::Tokenizer,
                })?;
            return strata
                .run_generation(
                    strata_web::StrataWebTurn {
                        tokenizer: tokenizer.as_ref(),
                        gen_gate: self.gen_gate.as_ref(),
                        req,
                        buffer_events,
                    },
                    budget,
                    on_progress,
                    on_token,
                )
                .await;
        }
        let engine = self
            .engine
            .as_ref()
            .ok_or(WebError::EngineNotInitialised {
                missing: EngineComponent::Engine,
            })
            .map(Arc::clone)?;
        let tokenizer = self
            .tokenizer
            .as_ref()
            .ok_or(WebError::EngineNotInitialised {
                missing: EngineComponent::Tokenizer,
            })
            .map(Arc::clone)?;

        let encoded = Self::encode_generation_prompt(&engine, tokenizer.as_ref(), req)?;
        let token_budget = encoded.token_budget;
        let initial_thinking = encoded.initial_thinking;
        let governor = governor::build_web_reasoning_governor(
            &engine,
            req,
            encoded.opened_think_pair,
            token_budget,
        );

        let sampling = resolve_sampling_options(&engine.default_gen_config, req);

        let _gen_guard = match self.gen_gate.as_ref() {
            Some(gate) => Some(gate.lock().await),
            None => None,
        };
        let PreparedWebSession {
            mut session,
            effective_prompt_ids,
            checkin_meta,
        } = prepare_session_and_prompt_ids(
            self.sessions.as_deref(),
            &engine,
            req.session_id.as_ref(),
            encoded.text_prompt_ids,
            encoded.mm_prompt,
        )?;
        let mut buffered_events = buffer_events.then(|| VecDeque::with_capacity(token_budget + 1));
        let mut stopped_by_caller = false;
        let parser_dialect =
            stream_parser::parser_dialect_for_model_type(Self::resolve_engine_model_type(&engine));
        let mut stream_parser = WebStreamTokenParser::with_dialect_and_initial_thinking(
            parser_dialect,
            initial_thinking,
        );
        let mut token_events_scratch = Vec::new();
        let gen_res = Box::pin(
            engine.generate_async_with_session_budget_progress_governor_and_text(
                GovernedAsyncGenerateRequest {
                    session: &mut session,
                    budget,
                    prompt: &effective_prompt_ids,
                    max_tokens: token_budget,
                    options: &sampling,
                    governor,
                },
                on_progress,
                |token_id, decoded_text| {
                    if stopped_by_caller {
                        return false;
                    }
                    stream_parser.push_token_into(
                        decoded_text,
                        Some(token_id),
                        &mut token_events_scratch,
                    );
                    emit_drained_token_events(
                        &mut token_events_scratch,
                        &mut buffered_events,
                        &mut stopped_by_caller,
                        &mut on_token,
                    )
                },
            ),
        )
        .await;
        if gen_res.is_ok() {
            engine.model.context.reclaim_ephemeral_buffers();
        }

        self.finalize_generation_result(
            gen_res,
            GenerationFinalizeState {
                session_id: req.session_id.as_ref(),
                session,
                checkin_meta,
                stopped_by_caller,
                stream_parser,
                buffered_events,
            },
            &mut on_token,
        )
    }

    fn finalize_generation_result<T>(
        &self,
        gen_res: flm_common::Result<Vec<u32>>,
        mut state: GenerationFinalizeState<'_>,
        on_token: &mut T,
    ) -> Result<WebGenerationHandle>
    where
        T: FnMut(TokenEvent) -> bool,
    {
        match gen_res {
            Ok(generated_ids) => {
                tracing::trace!(
                    generated_tokens = generated_ids.len(),
                    "WebLocalBackend generation completed"
                );
                flush_trailing_stream_events(
                    &mut state.stream_parser,
                    state.buffered_events.as_mut(),
                    state.stopped_by_caller,
                    on_token,
                );
                checkin_session(
                    self.sessions.as_deref(),
                    state.session_id,
                    state.checkin_meta,
                    *state.session,
                );
                let final_events = match state.buffered_events {
                    Some(mut events) => {
                        events.push_back(TokenEvent::Finish);
                        events
                    }
                    None => VecDeque::new(),
                };
                Ok(WebGenerationHandle::new(final_events)
                    .with_tool_calls(state.stream_parser.into_tool_calls()))
            }
            Err(flm_common::Error::Compute(ref msg))
                if msg.contains(flm_engine::ERR_YIELD_BUDGET_ABORTED) =>
            {
                let abort_meta = if state.session.step == state.session.token_history.len() {
                    state.checkin_meta
                } else {
                    state.session.reset();
                    WebMediaCheckinMeta::empty()
                };
                checkin_session(
                    self.sessions.as_deref(),
                    state.session_id,
                    abort_meta,
                    *state.session,
                );
                let mut handle = state
                    .buffered_events
                    .map_or_else(
                        || WebGenerationHandle::new(VecDeque::new()),
                        WebGenerationHandle::new,
                    )
                    .with_tool_calls(state.stream_parser.into_tool_calls());
                handle.abort();
                Ok(handle)
            }
            Err(flm_common::Error::Tensor(ref msg))
                if msg.contains(MAX_POS_EMBEDDINGS_ERR_SUBSTR) =>
            {
                flush_trailing_stream_events(
                    &mut state.stream_parser,
                    state.buffered_events.as_mut(),
                    state.stopped_by_caller,
                    on_token,
                );
                checkin_session(
                    self.sessions.as_deref(),
                    state.session_id,
                    state.checkin_meta,
                    *state.session,
                );
                let final_events = match state.buffered_events {
                    Some(mut events) => {
                        events.push_back(TokenEvent::Finish);
                        events
                    }
                    None => VecDeque::new(),
                };
                Ok(WebGenerationHandle::new(final_events)
                    .with_tool_calls(state.stream_parser.into_tool_calls()))
            }
            Err(err) => Err(WebError::Engine(format!(
                "Engine::generate_async failed: {err}"
            ))),
        }
    }
}

impl Default for WebLocalBackend {
    fn default() -> Self {
        Self::new()
    }
}

impl InferenceBackend for WebLocalBackend {
    fn caps(&self) -> &BackendCaps {
        &self.caps
    }

    fn parser_dialect(&self) -> ParserDialect {
        if self.strata.is_some() {
            return ParserDialect::Standard;
        }
        let model_type = self
            .engine
            .as_deref()
            .and_then(Self::resolve_engine_model_type);
        stream_parser::parser_dialect_for_model_type(model_type)
    }

    fn default_thinking_enabled(&self) -> bool {
        if self.strata.is_some() {
            return false;
        }
        let model_type = self
            .engine
            .as_deref()
            .and_then(Self::resolve_engine_model_type);
        crate::prompt_media::default_thinking_enabled_for_model_type(model_type)
    }

    /// Always returns `false`: `WebLocalBackend` runs [`WebStreamTokenParser`] internally and
    /// emits pre-separated [`TokenEvent::Reasoning`] and [`TokenEvent::Content`] events, so
    /// downstream callers must not seed a second `StreamingToolParser` in the thinking state.
    fn prompt_prefills_open_think(&self, _enable_thinking: bool) -> bool {
        false
    }

    fn count_tokens(&self, text: &str) -> Option<TokenCount> {
        let tok = self.tokenizer.as_ref()?;
        match tok.encode(text, false) {
            Ok(ids) => {
                let count = u32::try_from(ids.len()).unwrap_or_else(|err| {
                    tracing::debug!(error = %err, "WebLocalBackend token count exceeded u32::MAX");
                    u32::MAX
                });
                Some(TokenCount::new(count))
            }
            Err(err) => {
                tracing::debug!(error = %err, "WebLocalBackend count_tokens encode failed");
                None
            }
        }
    }

    fn generate(&self, req: GenerateRequest) -> GenerateFuture<'_> {
        Box::pin(async move {
            let handle = self
                .execute_generation_pipeline(&req)
                .await
                .map_err(|e| e.to_string())?;
            let dyn_handle: Box<dyn GenerationHandle> = Box::new(handle);
            Ok(dyn_handle)
        })
    }
}

/// Generation handle draining the token events produced by `WebLocalBackend`.
#[derive(Debug)]
pub struct WebGenerationHandle {
    events: Arc<Mutex<VecDeque<TokenEvent>>>,
    aborted: Arc<AtomicBool>,
    tool_calls: Vec<ToolCallDelta>,
}

impl WebGenerationHandle {
    /// Build a handle over an already-produced event queue.
    #[must_use]
    pub fn new(events: VecDeque<TokenEvent>) -> Self {
        Self {
            events: Arc::new(Mutex::new(events)),
            aborted: Arc::new(AtomicBool::new(false)),
            tool_calls: Vec::new(),
        }
    }

    /// Attaches parsed tool call deltas emitted during generation.
    #[must_use]
    pub fn with_tool_calls(mut self, tool_calls: Vec<ToolCallDelta>) -> Self {
        self.tool_calls = tool_calls;
        self
    }

    /// Returns any parsed tool call deltas captured during generation.
    #[must_use]
    pub fn tool_calls(&self) -> &[ToolCallDelta] {
        &self.tool_calls
    }

    /// Moves captured tool call deltas out of this handle without cloning (`L181.C`).
    #[must_use]
    pub fn take_tool_calls(&mut self) -> Vec<ToolCallDelta> {
        std::mem::take(&mut self.tool_calls)
    }

    /// Returns `true` if this handle has been signaled to abort.
    #[must_use]
    pub fn is_aborted(&self) -> bool {
        self.aborted.load(Ordering::Acquire)
    }
}

fn emit_drained_token_events<T>(
    scratch: &mut Vec<TokenEvent>,
    buffered_events: &mut Option<VecDeque<TokenEvent>>,
    stopped_by_caller: &mut bool,
    on_token: &mut T,
) -> bool
where
    T: FnMut(TokenEvent) -> bool,
{
    let mut keep_going = true;
    for ev in scratch.drain(..) {
        if let Some(events) = buffered_events.as_mut() {
            events.push_back(ev.clone());
        }
        if !on_token(ev) {
            *stopped_by_caller = true;
            keep_going = false;
            break;
        }
    }
    scratch.clear();
    keep_going
}

impl GenerationHandle for WebGenerationHandle {
    fn next_event(&mut self) -> NextEventFuture<'_> {
        Box::pin(async move {
            if self.aborted.load(Ordering::Acquire) {
                return Some(TokenEvent::Finish);
            }
            match self.events.lock() {
                Ok(mut guard) => guard.pop_front(),
                Err(err) => Some(TokenEvent::Error(format!("Lock poisoned: {err}"))),
            }
        })
    }

    fn abort(&mut self) {
        self.aborted.store(true, Ordering::Release);
        match self.events.lock() {
            Ok(mut guard) => {
                guard.clear();
                guard.push_back(TokenEvent::Finish);
            }
            Err(err) => tracing::warn!(%err, "failed to lock events on abort"),
        }
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests;
