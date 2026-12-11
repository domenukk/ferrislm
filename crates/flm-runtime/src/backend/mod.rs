#![forbid(unsafe_code)]
//! `LocalBackend` implementation connecting application layers to `Runtime`.

use std::sync::Arc;

use flm_agent::TokenCount;
use flm_common::TokenId;
use flm_engine::Engine;

pub use crate::worker::prepare::{
    EphemeralPrefixPolicy, ScopedRequestTools, build_scoped_request_tools,
    compute_message_boundary_indices_single_pass, compute_request_config_fingerprint,
    format_messages_to_prompt_with_tools, stage_request_tools_and_compute_fingerprint,
    stage_request_tools_with_key,
};
use crate::{
    config::{DEFAULT_MODEL_NAME, RuntimeOptions},
    error::Result,
    handle::GenerationHandle,
    runtime::Runtime,
    types::{
        BackendCaps, GenerateRequest, MemoryPressure, ModelInfo, PrincipalScope, SessionId,
        StatsFrame, ThermalState, YieldRequest,
    },
};

/// Fallibly converts `config_val` (`ModelConfig.max_position_embeddings`) to [`TokenCount`] (`L114.A.4`).
///
/// # Errors
/// Returns [`flm_common::ContextCapacityError`] when `config_val == 0` or `config_val > u32::MAX as usize`.
pub fn resolve_max_context_length(
    config_val: usize,
) -> std::result::Result<TokenCount, flm_common::ContextCapacityError> {
    flm_common::try_resolve_max_context_length(config_val).map(|tc| TokenCount::new(tc.get()))
}

/// Resolves `config_val` (`ModelConfig.max_position_embeddings`) into a typed [`flm_common::ContextCapacity`] (`L114.A.1`, `L114.A.4`).
#[must_use]
pub fn resolve_context_capacity(config_val: usize) -> flm_common::ContextCapacity {
    flm_common::resolve_context_capacity(config_val)
}

/// Resolve [`flm_agent::ExecutionPath`] from `engine` (`L178.B.1`).
///
/// Checks `engine.force_cpu` and the concrete `flm_ops::CpuDevice` [`core::any::TypeId`] first so
/// native CPU reference execution reports [`flm_agent::ExecutionPath::CpuReference`], while software
/// Vulkan/WebGPU rasterizers (such as Mesa Lavapipe, whose `DeviceKindHint` is also `Cpu`) honestly
/// report [`flm_agent::ExecutionPath::GpuVulkan`] or [`flm_agent::ExecutionPath::WebGpu`].
#[must_use]
pub fn resolve_engine_execution_path(engine: &Engine) -> flm_agent::ExecutionPath {
    static CPU_DEVICE_TYPE_ID: std::sync::OnceLock<core::any::TypeId> = std::sync::OnceLock::new();
    let cpu_type_id = *CPU_DEVICE_TYPE_ID
        .get_or_init(|| core::any::Any::type_id(flm_engine::create_cpu_device().as_ref().as_any()));
    let context = engine.model.context.as_ref();
    if engine.force_cpu || core::any::Any::type_id(context.as_any()) == cpu_type_id {
        return flm_agent::ExecutionPath::CpuReference;
    }
    match context.backend_kind() {
        gpu_compute::BackendKind::Vulkan => flm_agent::ExecutionPath::GpuVulkan,
        gpu_compute::BackendKind::Wgpu => flm_agent::ExecutionPath::WebGpu,
    }
}

static LOCAL_BACKEND_RUNTIMES: std::sync::LazyLock<
    std::sync::Mutex<std::collections::HashMap<usize, std::sync::Weak<Runtime>>>,
> = std::sync::LazyLock::new(|| std::sync::Mutex::new(std::collections::HashMap::new()));

pub(crate) fn try_resolve_local_backend_engine(
    backend: &dyn flm_agent::InferenceBackend,
) -> Option<Arc<Engine>> {
    let addr = std::ptr::from_ref::<dyn flm_agent::InferenceBackend>(backend).cast::<()>() as usize;
    let mut guard = LOCAL_BACKEND_RUNTIMES
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    guard.retain(|_, weak| weak.strong_count() > 0);
    guard
        .get(&addr)
        .and_then(std::sync::Weak::upgrade)
        .map(|rt| rt.engine())
}

/// `chat_template.jinja` statement with which Bailing V3 keeps the reasoning of every earlier
/// assistant turn in the prompt instead of rendering it as `<think></think>` (`L172.C.3`).
const PRESERVED_THINKING_JINJA_MARKER: &str = "preserved_thinking = true";

/// Whether the checkpoint's own chat template re-renders earlier assistant turns' reasoning.
fn template_preserves_historical_reasoning(
    source: &flm_tokenizer::CheckpointTemplateSource,
) -> bool {
    match source.try_resolved_jinja() {
        Ok(Some(jinja)) => jinja.contains(PRESERVED_THINKING_JINJA_MARKER),
        Ok(None) => false,
        Err(err) => {
            tracing::debug!(
                error = %err,
                "No resolvable chat template; earlier turns' reasoning stays out of the prompt"
            );
            false
        }
    }
}

/// Trait defining the core inference backend interface per `docs/design/application_surface.md` §15.2.
pub trait InferenceBackend: Send + Sync + std::fmt::Debug {
    /// Return metadata about the served model.
    fn model_info(&self) -> ModelInfo;

    /// Tokenize text into strongly-typed token identifiers.
    ///
    /// # Errors
    /// Returns [`crate::error::RuntimeError::Engine`] if encoding fails.
    fn tokenize(&self, text: &str, add_special: bool) -> Result<Vec<TokenId>>;

    /// Count the number of tokens in text.
    ///
    /// # Errors
    /// Returns [`crate::error::RuntimeError::Engine`] if token counting fails.
    fn count_tokens(&self, text: &str) -> Result<TokenCount>;

    /// Enqueue a generation request, returning immediately with a cancellable handle.
    ///
    /// # Errors
    /// Returns [`crate::error::RuntimeError::QueueFull`] or [`crate::error::RuntimeError::WorkerChannelClosed`].
    fn submit(&self, req: GenerateRequest) -> Result<GenerationHandle>;

    /// Query backend capabilities.
    fn capabilities(&self) -> BackendCaps;

    /// Signal a yield for an active session entering an idle tool execution gap (`docs/design/serve.md` §16.4.3).
    ///
    /// # Errors
    /// Returns [`crate::error::RuntimeError::WorkerChannelClosed`] or [`crate::error::RuntimeError::QueueFull`].
    fn yield_slot(&self, req: YieldRequest) -> Result<()>;

    /// Signal a memory pressure level change (`docs/design/serve.md` §16.4.5).
    ///
    /// # Errors
    /// Returns [`crate::error::RuntimeError::WorkerChannelClosed`] or [`crate::error::RuntimeError::QueueFull`].
    fn set_memory_pressure(&self, level: MemoryPressure) -> Result<()>;

    /// Signal a thermal throttling state change (`docs/design/serve.md` §16.4.5).
    ///
    /// # Errors
    /// Returns [`crate::error::RuntimeError::WorkerChannelClosed`] or [`crate::error::RuntimeError::QueueFull`].
    fn set_thermal_state(&self, state: ThermalState) -> Result<()>;
}

/// Snapshot of the most recently submitted sampling parameters captured by [`LocalBackend::submit`] (`L114.B.1`).
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct SubmittedSamplingDiagnostic {
    /// Fully-resolved temperature.
    pub temperature: f32,
    /// Fully-resolved top-p.
    pub top_p: Option<f32>,
    /// Fully-resolved top-k.
    pub top_k: Option<usize>,
    /// Fully-resolved repetition penalty.
    pub repetition_penalty: Option<f32>,
    /// Optional seed.
    pub seed: Option<u64>,
}

static LAST_SUBMITTED_SAMPLING_DIAGNOSTIC: std::sync::Mutex<Option<SubmittedSamplingDiagnostic>> =
    std::sync::Mutex::new(None);

/// Read the most recently captured [`SubmittedSamplingDiagnostic`] from [`LocalBackend::submit`] (`L114.B.1`).
#[must_use]
pub fn last_submitted_sampling_diagnostic() -> Option<SubmittedSamplingDiagnostic> {
    match LAST_SUBMITTED_SAMPLING_DIAGNOSTIC.lock() {
        Ok(guard) => guard.clone(),
        Err(poisoned) => poisoned.into_inner().clone(),
    }
}

pub use crate::ttft_by_session::{
    record_ttft_breakdown_for_session, take_ttft_breakdown_for_session,
};

impl flm_common::SamplingRequestSource for GenerateRequest {
    fn request_temperature(&self) -> Option<f32> {
        Some(self.temperature)
    }

    fn request_top_p(&self) -> Option<f32> {
        self.top_p
    }

    fn request_top_k(&self) -> Option<usize> {
        self.top_k
    }

    fn request_min_p(&self) -> Option<f32> {
        self.min_p
    }

    fn request_typical_p(&self) -> Option<f32> {
        self.typical_p
    }

    fn request_mirostat_tau(&self) -> Option<f32> {
        self.mirostat_tau
    }

    fn request_repetition_penalty(&self) -> Option<f32> {
        self.repetition_penalty
    }

    fn request_seed(&self) -> Option<u64> {
        self.seed
    }

    fn request_max_tokens(&self) -> Option<usize> {
        self.max_tokens
    }

    fn request_greedy(&self) -> bool {
        self.greedy || self.temperature <= 0.0
    }
}

/// On-device local inference backend wrapping [`Runtime`] and [`Engine`].
#[derive(Debug, Clone)]
pub struct LocalBackend {
    runtime: Arc<Runtime>,
    model_id: String,
    agent_caps: flm_agent::BackendCaps,
    default_thinking_enabled: bool,
    /// See [`flm_agent::InferenceBackend::preserves_historical_reasoning`].
    preserves_historical_reasoning: bool,
    /// See [`flm_agent::InferenceBackend::parser_dialect`].
    parser_dialect: flm_agent::ParserDialect,
    /// Whether enabling thinking causes the prompt template to pre-fill an opening think delimiter.
    prefills_open_think_when_enabled: bool,
    context_capacity: flm_common::ContextCapacity,
    active_adapter: crate::prefix_cache::AdapterIdentity,
    scope: PrincipalScope,
    model_sampling_defaults: flm_common::ModelSamplingDefaults,
    user_sampling_config: flm_common::SamplingConfig,
    default_stop_tokens: Vec<u32>,
    default_config_fingerprint: Option<crate::prefix_cache::ConfigFingerprint>,
    reasoning_budget: Option<usize>,
    last_ttft_breakdown: Arc<std::sync::Mutex<Option<crate::types::TtftBreakdown>>>,
}

struct ResolvedTemplateReasoningProfile {
    supports_reasoning: bool,
    default_thinking_enabled: bool,
    parser_dialect: flm_agent::ParserDialect,
    prefills_open_think_when_enabled: bool,
}

impl LocalBackend {
    /// Return the most recently recorded [`crate::types::TtftBreakdown`] on this backend (`L153.F.1`).
    #[must_use]
    pub fn last_ttft_breakdown(&self) -> Option<crate::types::TtftBreakdown> {
        match self.last_ttft_breakdown.lock() {
            Ok(guard) => guard.clone(),
            Err(poisoned) => poisoned.into_inner().clone(),
        }
    }

    /// Take the most recently recorded [`crate::types::TtftBreakdown`] on this backend (`L153.F.1`).
    #[must_use]
    pub fn take_last_ttft_breakdown(&self) -> Option<crate::types::TtftBreakdown> {
        match self.last_ttft_breakdown.lock() {
            Ok(mut guard) => guard.take(),
            Err(poisoned) => poisoned.into_inner().take(),
        }
    }

    /// Return a reference to the underlying runtime's [`crate::lora::AdapterHotSwapManager`].
    #[must_use]
    pub fn lora_manager(&self) -> &Arc<crate::lora::AdapterHotSwapManager> {
        self.runtime.lora_manager()
    }

    /// Return the unique monotonic identifier isolating this backend's session registry.
    #[must_use]
    pub fn registry_id(&self) -> u64 {
        self.runtime.registry_id()
    }

    /// Create a new `LocalBackend` from an existing `Runtime`.
    #[must_use]
    pub fn new(runtime: Arc<Runtime>) -> Self {
        let engine = runtime.engine();
        let (context_capacity, max_ctx) =
            match resolve_max_context_length(engine.model.config.max_position_embeddings) {
                Ok(tokens) => (
                    flm_common::ContextCapacity::Known(flm_common::TokenCount::new(tokens.get())),
                    tokens,
                ),
                Err(reason) => (
                    flm_common::ContextCapacity::Unavailable { reason },
                    TokenCount::new(0),
                ),
            };
        let execution_path = resolve_engine_execution_path(&engine);

        let model_type = engine
            .model
            .config
            .model_type
            .as_deref()
            .unwrap_or_else(|| engine.model.spec().arch.as_str());
        let template_source = match engine.model.model_dir {
            Some(ref dir) => flm_tokenizer::CheckpointTemplateSource::from_model_dir(dir)
                .with_model_type(model_type),
            None => flm_tokenizer::CheckpointTemplateSource::from_model_type(model_type),
        };
        let template_profile = match flm_tokenizer::ChatTemplate::resolve(&template_source) {
            Ok(tpl) => {
                let supports_reasoning = tpl.supports_thinking;
                let default_thinking_enabled =
                    tpl.supports_thinking && tpl.thinking == flm_tokenizer::ThinkingOption::On;
                let parser_dialect = tpl.parser_dialect();
                let prefills_open_think_when_enabled = tpl
                    .with_thinking(flm_tokenizer::ThinkingOption::On)
                    .prompt_prefills_open_think();
                ResolvedTemplateReasoningProfile {
                    supports_reasoning,
                    default_thinking_enabled,
                    parser_dialect,
                    prefills_open_think_when_enabled,
                }
            }
            Err(err) => {
                tracing::debug!(
                    error = %err,
                    "Failed to resolve chat template for reasoning capabilities; defaulting to standard non-reasoning"
                );
                ResolvedTemplateReasoningProfile {
                    supports_reasoning: false,
                    default_thinking_enabled: false,
                    parser_dialect: flm_agent::ParserDialect::Standard,
                    prefills_open_think_when_enabled: false,
                }
            }
        };
        let supports_reasoning = template_profile.supports_reasoning;
        let default_thinking_enabled = template_profile.default_thinking_enabled;
        let preserves_historical_reasoning =
            supports_reasoning && template_preserves_historical_reasoning(&template_source);

        let agent_caps = flm_agent::BackendCaps {
            supports_reasoning,
            supports_tools: true,
            max_context_length: max_ctx,
            execution_path,
        };

        let default_stop_tokens = engine.tokenizer.eos_token_ids().to_vec();
        Self {
            runtime,
            model_id: DEFAULT_MODEL_NAME.to_owned(),
            agent_caps,
            default_thinking_enabled,
            preserves_historical_reasoning,
            parser_dialect: template_profile.parser_dialect,
            prefills_open_think_when_enabled: template_profile.prefills_open_think_when_enabled,
            context_capacity,
            active_adapter: crate::prefix_cache::AdapterIdentity::None,
            scope: PrincipalScope::default(),
            model_sampling_defaults: flm_common::ModelSamplingDefaults::default(),
            user_sampling_config: flm_common::SamplingConfig::default(),
            default_stop_tokens,
            default_config_fingerprint: None,
            reasoning_budget: None,
            last_ttft_breakdown: Arc::new(std::sync::Mutex::new(None)),
        }
    }

    /// Configure an optional reasoning (`<think>`) token budget cap for translated requests.
    #[must_use]
    pub const fn with_reasoning_budget(mut self, reasoning_budget: Option<usize>) -> Self {
        self.reasoning_budget = reasoning_budget;
        self
    }

    /// Return the configured reasoning (`<think>`) token budget cap, if any.
    #[must_use]
    pub const fn reasoning_budget(&self) -> Option<usize> {
        self.reasoning_budget
    }

    /// Override the canonical model identifier reported by [`Self::model_id`] and [`Self::model_info`].
    #[must_use]
    pub fn with_model_id(mut self, model_id: impl Into<String>) -> Self {
        let candidate = model_id.into();
        if !candidate.trim().is_empty() {
            self.model_id = candidate;
        }
        self
    }

    /// Return the resolved [`flm_common::ContextCapacity`] for the attached checkpoint (`L114.A.1`, `L114.A.4`).
    #[must_use]
    pub const fn context_capacity(&self) -> flm_common::ContextCapacity {
        self.context_capacity
    }

    /// Configure the checkpoint's [`flm_common::ModelSamplingDefaults`] (from `generation_config.json`) (`L114.B.2`).
    #[must_use]
    pub const fn with_model_sampling_defaults(
        mut self,
        defaults: flm_common::ModelSamplingDefaults,
    ) -> Self {
        self.model_sampling_defaults = defaults;
        self
    }

    /// Return the attached checkpoint's [`flm_common::ModelSamplingDefaults`] (`L114.B.2`).
    #[must_use]
    pub const fn model_sampling_defaults(&self) -> &flm_common::ModelSamplingDefaults {
        &self.model_sampling_defaults
    }

    /// Configure user-level [`flm_common::SamplingConfig`] overrides (`L114.B.2`).
    #[must_use]
    pub const fn with_user_sampling_config(mut self, user: flm_common::SamplingConfig) -> Self {
        self.user_sampling_config = user;
        self
    }

    /// Return user-level [`flm_common::SamplingConfig`] overrides (`L114.B.2`).
    #[must_use]
    pub const fn user_sampling_config(&self) -> &flm_common::SamplingConfig {
        &self.user_sampling_config
    }

    /// Return the active 32-byte SHA-256 [`crate::prefix_cache::AdapterIdentity`] bound to this backend (`L83.B.3`).
    #[must_use]
    pub const fn active_adapter_identity(&self) -> crate::prefix_cache::AdapterIdentity {
        self.active_adapter
    }

    /// Configure the principal security scope applied to translated agent requests (`L85.B.2`).
    #[must_use]
    pub fn with_scope(mut self, scope: PrincipalScope) -> Self {
        self.scope = scope;
        self
    }

    /// Clamp the advertised `max_context_length` to an optional `[backends.local].max_context` user override.
    #[must_use]
    pub fn with_max_context_override(mut self, max_context: Option<usize>) -> Self {
        self.context_capacity = self.context_capacity.with_max_context_override(max_context);
        self.agent_caps.max_context_length = match self.context_capacity {
            flm_common::ContextCapacity::Known(tokens) => TokenCount::new(tokens.get()),
            flm_common::ContextCapacity::Unavailable { .. } => TokenCount::new(0),
        };
        self
    }

    /// Configure the stop token IDs applied to translated agent requests (`L85.B.2`).
    #[must_use]
    pub fn with_stop_tokens(mut self, stop_tokens: Vec<u32>) -> Self {
        self.default_stop_tokens = stop_tokens;
        self
    }

    /// Configure an explicit [`crate::prefix_cache::ConfigFingerprint`] for translated agent requests (`L85.B.2`).
    #[must_use]
    pub const fn with_config_fingerprint(
        mut self,
        fp: crate::prefix_cache::ConfigFingerprint,
    ) -> Self {
        self.default_config_fingerprint = Some(fp);
        self
    }

    /// Produce an [`crate::session::AnchorSnapshot`] for `session_id` without blocking Tokio threads (`L85.B.1`).
    #[must_use]
    pub fn snapshot_anchor(
        &self,
        session_id: &SessionId,
    ) -> Option<crate::session::AnchorSnapshot> {
        self.runtime.snapshot_anchor(session_id)
    }

    /// Asynchronously produce an [`crate::session::AnchorSnapshot`] for `session_id` (`L85.B.1`).
    pub async fn snapshot_anchor_async(
        &self,
        session_id: &SessionId,
    ) -> Option<crate::session::AnchorSnapshot> {
        self.runtime.snapshot_anchor_async(session_id).await
    }

    fn resolve_effective_config_fingerprint(&self) -> crate::prefix_cache::ConfigFingerprint {
        if let Some(fp) = self.default_config_fingerprint {
            return fp;
        }
        let effective_adapter = if self.active_adapter == crate::prefix_cache::AdapterIdentity::None
        {
            self.runtime.active_adapter_identity()
        } else {
            self.active_adapter
        };
        let engine = self.runtime.engine();
        crate::prefix_cache::ConfigFingerprint::from_config_with_adapter(
            &engine.model.config,
            effective_adapter,
            None,
            engine.model.config.max_position_embeddings,
        )
    }

    /// Starts background speculative prefill of the stable prefix while typing (`L153.H.4`).
    ///
    /// Prefills the stable history prefix while the user is typing in the composer,
    /// so that on submit the turn's TTFT breakdown reports `reused_tokens` covering the full history.
    /// Can be cancelled via the returned [`GenerationHandle`] if the user edits previous text.
    ///
    /// # Errors
    /// Returns [`crate::error::RuntimeError`] if submitting the speculative task fails.
    pub fn start_speculative_prefill(
        &self,
        session_id: &SessionId,
        stable_prefix_tokens: Vec<u32>,
    ) -> Result<Option<GenerationHandle>> {
        let req = GenerateRequest {
            prompt_tokens: Some(stable_prefix_tokens),
            max_tokens: Some(0),
            session_id: Some(session_id.clone()),
            scope: self.scope.clone(),
            config_fingerprint: Some(self.resolve_effective_config_fingerprint()),
            stop_tokens: self.default_stop_tokens.clone(),
            greedy: true,
            ..GenerateRequest::default()
        };
        let handle = self.submit(req)?;
        Ok(Some(handle))
    }

    /// Translate an [`flm_agent::GenerateRequest`] into an [`crate::types::GenerateRequest`],
    /// resolving sampling fields via [`flm_common::SamplingPolicy::resolve`] (`L114.B.2`, `L114.B.3`).
    #[must_use]
    pub fn translate_agent_generate_request(
        &self,
        req: flm_agent::GenerateRequest,
    ) -> GenerateRequest {
        let effective_adapter = if self.active_adapter == crate::prefix_cache::AdapterIdentity::None
        {
            self.runtime.active_adapter_identity()
        } else {
            self.active_adapter
        };
        let (_computed_fp, scoped_req_tools) =
            build_scoped_request_tools(&req.tools, req.tool_choice.as_ref(), effective_adapter);
        let staged_key = scoped_req_tools.key;
        let scoped_tools = (!scoped_req_tools.tools.is_empty()).then_some(scoped_req_tools.tools);
        let fp = self.resolve_effective_config_fingerprint();
        let resolved_sampler = flm_common::SamplingPolicy::resolve(
            &self.model_sampling_defaults,
            &self.user_sampling_config,
            &req,
        );
        let remaining_ctx = (self.agent_caps.max_context_length.get() > 0)
            .then(|| self.agent_caps.max_context_length.get() as usize);
        let resolved_max_tokens = flm_common::SamplingPolicy::resolve_max_tokens(
            &self.model_sampling_defaults,
            &self.user_sampling_config,
            &req,
            remaining_ctx,
        );
        let grammar_schema = req.grammar_schema.clone().or_else(|| {
            flm_agent::grammar_automaton::build_tool_call_json_schema(
                &req.tools,
                req.tool_choice.as_ref(),
            )
            .map(|s| s.to_string())
        });
        let prompt_tokens = if req.messages.is_empty() {
            req.partial_token_ids.filter(|t| !t.is_empty())
        } else {
            None
        };
        GenerateRequest {
            turn_id: None,
            session_id: req.session_id.map(|s| SessionId::new(s.as_str())),
            scope: self.scope.clone(),
            config_fingerprint: Some(fp),
            staged_tools_key: Some(staged_key),
            scoped_tools,
            prompt: None,
            prompt_tokens,
            messages: req.messages,
            temperature: resolved_sampler.temperature,
            top_p: resolved_sampler.top_p,
            top_k: resolved_sampler.top_k,
            repetition_penalty: resolved_sampler.repetition_penalty,
            seed: resolved_sampler.seed,
            greedy: resolved_sampler.temperature <= 0.0,
            max_tokens: resolved_max_tokens,
            stop_tokens: self.default_stop_tokens.clone(),
            priority: req.priority,
            mode: req.mode,
            enable_thinking: req.enable_thinking,
            tools: req.tools,
            tool_choice: req.tool_choice,
            grammar_schema,
            min_p: resolved_sampler.min_p,
            typical_p: resolved_sampler.typical_p,
            mirostat_tau: resolved_sampler.mirostat_v2.as_ref().map(|m| m.tau),
            reasoning_budget: req.reasoning_budget.or(self.reasoning_budget),
            lora_adapters: None,
        }
    }

    /// Construct a `LocalBackend` by initializing a new `Runtime` around an `Engine`.
    ///
    /// # Errors
    /// Returns [`crate::error::RuntimeError::Internal`] if runtime worker initialization fails.
    pub fn from_engine(engine: Arc<Engine>, options: RuntimeOptions) -> Result<Self> {
        let runtime = Arc::new(Runtime::new(engine, options)?);
        Ok(Self::new(runtime))
    }

    /// Access the underlying `Runtime` instance.
    #[must_use]
    pub const fn runtime(&self) -> &Arc<Runtime> {
        &self.runtime
    }

    /// Access the live underlying `Engine` instance.
    #[must_use]
    pub fn engine(&self) -> Arc<Engine> {
        self.runtime.engine()
    }

    /// Return the canonical model identifier served by this backend.
    #[must_use]
    pub fn model_id(&self) -> &str {
        &self.model_id
    }

    /// Return metadata about the served model.
    #[must_use]
    pub fn model_info(&self) -> ModelInfo {
        let engine = self.runtime.engine();
        let max_ctx = match resolve_max_context_length(engine.model.config.max_position_embeddings)
        {
            Ok(tokens) => tokens,
            Err(reason) => {
                tracing::warn!(
                    model_id = %self.model_id,
                    max_position_embeddings = engine.model.config.max_position_embeddings,
                    reason = %reason,
                    fallback_max_context_length = %self.agent_caps.max_context_length,
                    "Failed to resolve max_context_length from model config in model_info; falling back to agent_caps.max_context_length"
                );
                self.agent_caps.max_context_length
            }
        };
        ModelInfo {
            name: self.model_id.clone(),
            vocab_size: engine.model.config.vocab_size,
            max_context_length: max_ctx,
            hidden_size: engine.model.config.hidden_size,
            num_layers: engine.model.config.num_hidden_layers,
        }
    }

    /// Return capabilities supported by this backend.
    #[must_use]
    pub fn capabilities(&self) -> BackendCaps {
        BackendCaps {
            supports_reasoning: self.agent_caps.supports_reasoning,
            supports_tools: self.agent_caps.supports_tools,
            max_context_length: self.agent_caps.max_context_length,
            stats_cadence_hz: self.runtime.options().stats_hz,
        }
    }

    /// Tokenize input text into strongly-typed `TokenId`s.
    ///
    /// # Errors
    /// Returns [`crate::error::RuntimeError::Engine`] if encoding fails.
    pub fn tokenize(&self, text: &str, add_special: bool) -> Result<Vec<TokenId>> {
        let engine = self.runtime.engine();
        let raw_tokens = engine.tokenizer.encode(text, add_special)?;
        Ok(raw_tokens.into_iter().map(TokenId::new).collect())
    }

    /// Count tokens for input text.
    ///
    /// # Errors
    /// Returns [`crate::error::RuntimeError::Engine`] if token counting fails.
    pub fn count_tokens(&self, text: &str) -> Result<TokenCount> {
        let tokens = self.tokenize(text, false)?;
        let count = match u32::try_from(tokens.len()) {
            Ok(c) => c,
            Err(err) => {
                tracing::error!(
                    error = %err,
                    len = tokens.len(),
                    "Tokenized text length exceeds u32::MAX; saturating to u32::MAX"
                );
                u32::MAX
            }
        };
        Ok(TokenCount::new(count))
    }

    /// Enqueue a generation request.
    ///
    /// # Errors
    /// Returns [`crate::error::RuntimeError::QueueFull`] or [`crate::error::RuntimeError::WorkerChannelClosed`].
    pub fn submit(&self, req: GenerateRequest) -> Result<GenerationHandle> {
        tracing::debug!(
            temperature = req.temperature,
            top_p = ?req.top_p,
            top_k = ?req.top_k,
            repetition_penalty = ?req.repetition_penalty,
            seed = ?req.seed,
            "Submitting GenerateRequest with resolved SamplingParams (L114.B.1)"
        );
        let diag = SubmittedSamplingDiagnostic {
            temperature: req.temperature,
            top_p: req.top_p,
            top_k: req.top_k,
            repetition_penalty: req.repetition_penalty,
            seed: req.seed,
        };
        match LAST_SUBMITTED_SAMPLING_DIAGNOSTIC.lock() {
            Ok(mut guard) => {
                *guard = Some(diag);
            }
            Err(poisoned) => {
                *poisoned.into_inner() = Some(diag);
            }
        }
        self.runtime.submit(req)
    }

    /// Dispatch an arbitrary [`crate::worker::WorkerCommand`] directly to the runtime worker thread (`L80.C.2`).
    ///
    /// # Errors
    /// Returns [`crate::error::RuntimeError::WorkerChannelClosed`] or [`crate::error::RuntimeError::QueueFull`].
    pub fn send_command(&self, cmd: crate::worker::WorkerCommand) -> Result<()> {
        self.runtime.send_command(cmd)
    }

    /// Signal a yield for an active session entering an idle tool execution gap (`docs/design/serve.md` §16.4.3).
    ///
    /// # Errors
    /// Returns [`crate::error::RuntimeError::WorkerChannelClosed`] or [`crate::error::RuntimeError::QueueFull`].
    pub fn yield_slot(&self, req: YieldRequest) -> Result<()> {
        self.runtime.yield_slot(req)
    }

    /// Signal a memory pressure level change (`docs/design/serve.md` §16.4.5).
    ///
    /// # Errors
    /// Returns [`crate::error::RuntimeError::WorkerChannelClosed`] or [`crate::error::RuntimeError::QueueFull`].
    pub fn set_memory_pressure(&self, level: MemoryPressure) -> Result<()> {
        self.runtime.set_memory_pressure(level)
    }

    /// Signal a thermal throttling state change (`docs/design/serve.md` §16.4.5).
    ///
    /// # Errors
    /// Returns [`crate::error::RuntimeError::WorkerChannelClosed`] or [`crate::error::RuntimeError::QueueFull`].
    pub fn set_thermal_state(&self, state: ThermalState) -> Result<()> {
        self.runtime.set_thermal_state(state)
    }

    /// Access the underlying [`crate::memory_pressure::RuntimeMemoryController`].
    #[must_use]
    pub fn memory_controller(&self) -> &Arc<crate::memory_pressure::RuntimeMemoryController> {
        self.runtime.memory_controller()
    }

    /// Access the managed [`crate::prefix_cache::PrefixCache`].
    #[must_use]
    pub fn prefix_cache(&self) -> &Arc<std::sync::Mutex<crate::prefix_cache::PrefixCache>> {
        self.runtime.prefix_cache()
    }

    /// Query the current target `SlotPool` residency cap (in slots).
    #[must_use]
    pub fn slot_pool_cap(&self) -> usize {
        self.runtime.slot_pool_cap()
    }

    /// Set the target `SlotPool` residency cap (in slots).
    pub fn set_slot_pool_cap(&self, slots: usize) {
        self.runtime.set_slot_pool_cap(slots);
    }

    /// Register an open [`flm_safetensors::source::MmapSource`] shard for `MADV_DONTNEED` reclamation.
    pub fn register_mmap_source(&self, source: Arc<flm_safetensors::source::MmapSource>) {
        self.runtime.register_mmap_source(source);
    }

    /// Handle an Android `onTrimMemory(level)` lifecycle callback (`docs/android.md` §1.3.4, `L43.3`).
    #[must_use]
    pub fn on_trim_memory(
        &self,
        level: crate::memory_pressure::MemoryTrimLevel,
    ) -> crate::memory_pressure::MemoryTrimReport {
        self.runtime.on_trim_memory(level)
    }

    /// Produce a live snapshot telemetry [`StatsFrame`].
    #[must_use]
    pub fn stats(&self) -> StatsFrame {
        self.runtime.stats()
    }

    /// Alias for [`Self::stats`] providing current telemetry snapshot.
    #[must_use]
    pub fn current_stats(&self) -> StatsFrame {
        self.runtime.stats()
    }

    /// Access the shared telemetry [`crate::stats::StatsCollector`].
    #[must_use]
    pub fn stats_collector(&self) -> &Arc<crate::stats::StatsCollector> {
        self.runtime.stats_collector()
    }

    /// Computes live host-side `(pp_tok_s, tg_tok_s)` from atomic counters with zero GPU sync (`L194.B`).
    #[must_use]
    pub fn measured_prefill_and_decode_tok_s(&self) -> (Option<f32>, Option<f32>) {
        self.stats_collector().measured_prefill_and_decode_tok_s()
    }

    /// Format a human-readable summary of current backend telemetry and divergence statistics (`L153.F.2`).
    #[must_use]
    pub fn format_stats_summary(&self) -> String {
        self.runtime.format_stats_summary()
    }

    /// Query current in-flight task count.
    #[must_use]
    pub fn in_flight_count(&self) -> usize {
        self.runtime.in_flight_count()
    }

    /// Gracefully shutdown the runtime worker thread and join.
    pub fn shutdown(&self) {
        self.runtime.shutdown();
    }

    /// Create an `flm_agent::YieldHandler` bridge for the given session ID.
    #[must_use]
    pub fn create_yield_handler(&self, session_id: SessionId) -> Arc<dyn flm_agent::YieldHandler> {
        let runtime = Arc::clone(&self.runtime);
        Arc::new(flm_agent::FnYieldHandler::new(
            move |y: flm_agent::Yielded| {
                let req = YieldRequest::new(session_id.clone(), y.expected_idle);
                match runtime.yield_slot(req) {
                    Ok(()) => {}
                    Err(e) => {
                        tracing::warn!(error = %e, "Failed to send yield request from YieldHandler");
                    }
                }
            },
        ))
    }
}

impl InferenceBackend for LocalBackend {
    fn model_info(&self) -> ModelInfo {
        self.model_info()
    }

    fn tokenize(&self, text: &str, add_special: bool) -> Result<Vec<TokenId>> {
        self.tokenize(text, add_special)
    }

    fn count_tokens(&self, text: &str) -> Result<TokenCount> {
        self.count_tokens(text)
    }

    fn submit(&self, req: GenerateRequest) -> Result<GenerationHandle> {
        self.submit(req)
    }

    fn capabilities(&self) -> BackendCaps {
        self.capabilities()
    }

    fn yield_slot(&self, req: YieldRequest) -> Result<()> {
        self.yield_slot(req)
    }

    fn set_memory_pressure(&self, level: MemoryPressure) -> Result<()> {
        self.set_memory_pressure(level)
    }

    fn set_thermal_state(&self, state: ThermalState) -> Result<()> {
        self.set_thermal_state(state)
    }
}

mod agent_bridge;
